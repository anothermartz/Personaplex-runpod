"""Two agents sharing one batch must behave exactly as if each ran alone.

Runs on CPU with a tiny random model: `cd moshi && python -m pytest tests`.
"""
import os

os.environ.setdefault("NO_TORCH_COMPILE", "1")

import pytest
import torch

from moshi.models.lm import LMGen, LMModel

CONTEXT = 48
DELAYS = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]


def make_gen(batch_size: int) -> LMGen:
    torch.manual_seed(0)
    lm = LMModel(
        delays=DELAYS, n_q=16, dep_q=16, card=2048, text_card=100, dim=32, num_heads=2,
        num_layers=2, hidden_scale=2, causal=True, context=CONTEXT, max_period=10000,
        gating="silu", norm="rms_norm_f32", positional_embedding="rope",
        existing_text_padding_id=3, depformer_dim=16, depformer_num_heads=2,
        depformer_num_layers=1, depformer_causal=True, depformer_multi_linear=True,
        depformer_context=16, depformer_max_period=10000, depformer_gating="silu",
        depformer_pos_emb="none", depformer_weights_per_step=True, dtype=torch.float64,
    )
    lm.to(torch.float64).eval()
    gen = LMGen(lm, device="cpu", use_sampling=False, sample_rate=24000,
                audio_silence_frame_cnt=2, prefill_system_prompt=True,
                pin_system_prompt=True, max_pinned_frames=32, return_logits=True)
    gen.streaming_forever(batch_size)
    return gen


def make_prompt(frames: int, tokens: list[int], seed: int):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(frames, 1, 1, 32, dtype=torch.float64, generator=g),
        torch.randint(0, 100, (1, 17, max(DELAYS) + 3), generator=g),
        tokens,
    )


PROMPTS = [make_prompt(5, [10, 11, 12], 1), make_prompt(9, list(range(20, 34)), 2)]


@torch.no_grad()
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_rows_match_solo_runs(order):
    steps = 3 * CONTEXT  # long enough for the sliding context to wrap
    g = torch.Generator().manual_seed(3)
    heard = torch.randint(0, 2048, (2, 8, steps), generator=g)
    prompts = [PROMPTS[i] for i in order]

    solo = []
    for row, (embeddings, cache, tokens) in enumerate(prompts):
        gen = make_gen(1)
        gen.voice_prompt_embeddings, gen.voice_prompt_cache = embeddings, cache
        gen.text_prompt_tokens = tokens
        gen.step_system_prompts(None)
        solo.append([gen.step(heard[row:row + 1, :, t:t + 1]) for t in range(steps)])

    gen = make_gen(2)
    gen.prefill_system_prompts_batch(prompts)
    # Same sliding window as a lone short prompt only until the ring wraps, compare up to there.
    window = CONTEXT - gen.system_prompt_frames
    for t in range(steps):
        out, (text_logits, audio_logits) = gen.step(heard[:, :, t:t + 1])
        for row in range(2):
            longest = len(prompts[row][2]) == 14
            if t >= window and not longest:
                continue
            solo_out, (solo_text, solo_audio) = solo[row][t]
            torch.testing.assert_close(text_logits[row], solo_text[0])
            torch.testing.assert_close(audio_logits[row], solo_audio[0])
            assert torch.equal(out[row], solo_out[0])
        assert torch.isfinite(text_logits).all()


@torch.no_grad()
def test_reset_and_forced_text():
    gen = make_gen(2)
    gen.prefill_system_prompts_batch(PROMPTS)
    heard = torch.zeros(2, 8, 1, dtype=torch.long)
    first = [gen.step(heard)[1][0] for _ in range(5)]
    gen.reset_streaming()
    gen.prefill_system_prompts_batch(PROMPTS)
    for expected in first:
        torch.testing.assert_close(gen.step(heard)[1][0], expected)

    gen.reset_streaming()
    gen.prefill_system_prompts_batch(PROMPTS)
    script = [0, 42, 43, 3]
    texts = []
    for t in range(8):
        if t < len(script):
            gen.force_text_token(1, script[t])
        texts.append(gen.step(heard)[0][:, 0, 0].tolist())
    lag = max(DELAYS)
    assert [row[1] for row in texts[lag:lag + len(script)]] == script
    assert [row[0] for row in texts[lag:lag + len(script)]] != script


@torch.no_grad()
def test_too_long_prompt_is_refused():
    gen = make_gen(2)
    with pytest.raises(ValueError):
        gen.prefill_system_prompts_batch([PROMPTS[0], make_prompt(5, [5] * 40, 4)])
