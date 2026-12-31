"""Two agents sharing one batch must behave exactly as if each ran alone.

Runs on CPU with a tiny random model: `cd moshi && python -m pytest tests`.
"""
import os

os.environ.setdefault("NO_TORCH_COMPILE", "1")

import pytest
import torch

from moshi.models.lm import SILENCE_TOKENS, LMGen, LMModel

CONTEXT = 48
DELAYS = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]


def make_gen(batch_size: int, context: int = CONTEXT, max_pinned: int = 32) -> LMGen:
    torch.manual_seed(0)
    lm = LMModel(
        delays=DELAYS, n_q=16, dep_q=16, card=2048, text_card=100, dim=32, num_heads=2,
        num_layers=2, hidden_scale=2, causal=True, context=context, max_period=10000,
        gating="silu", norm="rms_norm_f32", positional_embedding="rope",
        existing_text_padding_id=3, depformer_dim=16, depformer_num_heads=2,
        depformer_num_layers=1, depformer_causal=True, depformer_multi_linear=True,
        depformer_context=16, depformer_max_period=10000, depformer_gating="silu",
        depformer_pos_emb="none", depformer_weights_per_step=True, dtype=torch.float64,
    )
    lm.to(torch.float64).eval()
    gen = LMGen(lm, device="cpu", use_sampling=False, sample_rate=24000,
                audio_silence_frame_cnt=2, prefill_system_prompt=True,
                pin_system_prompt=True, max_pinned_frames=max_pinned, return_logits=True)
    gen.streaming_forever(batch_size)
    return gen


def make_prompt(frames: int, tokens: list[int], seed: int):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(frames, 1, 1, 32, dtype=torch.float64, generator=g),
        torch.randint(0, 100, (1, 17, max(DELAYS) + 3), generator=g),
        tokens,
    )


PROMPTS = [make_prompt(5, [10, 11, 12], 1), make_prompt(9, list(range(20, 34)), 2),
           make_prompt(6, list(range(40, 57)), 5)]
g = torch.Generator().manual_seed(3)
HEARD = torch.randint(0, 2048, (2, 8, 4 * CONTEXT), generator=g)


@torch.no_grad()
def solo_run(prompt, row: int, begin: int, end: int, context: int = CONTEXT):
    """The same prompt alone, with as much memory as a row gets."""
    gen = make_gen(1, context, min(32, context - 1))
    gen.voice_prompt_embeddings, gen.voice_prompt_cache, gen.text_prompt_tokens = prompt
    gen.step_system_prompts(None)
    # Rows remember CONTEXT - max_pinned_frames frames, a lone short prompt leaves room for more.
    # They must agree until the row starts to forget.
    return [gen.step(HEARD[row:row + 1, :, t:t + 1]) for t in range(begin, end)]


def assert_same(actual, row, expected):
    out, (text_logits, audio_logits) = actual
    solo_out, (solo_text, solo_audio) = expected
    torch.testing.assert_close(text_logits[row], solo_text[0])
    torch.testing.assert_close(audio_logits[row], solo_audio[0])
    assert torch.equal(out[row], solo_out[0])


def start(gen, prompts):
    gen.start_rows()
    for row, prompt in enumerate(prompts):
        gen.restart_row(row, *prompt)


WINDOW = CONTEXT - 32


@torch.no_grad()
def test_rows_match_solo_runs():
    gen = make_gen(2)
    start(gen, PROMPTS[:2])
    solo = [solo_run(PROMPTS[row], row, 0, WINDOW) for row in range(2)]
    for t in range(WINDOW):
        out = gen.step(HEARD[:, :, t:t + 1])
        for row in range(2):
            assert_same(out, row, solo[row][t])


@torch.no_grad()
def test_full_length_prompt_matches_solo_after_forgetting():
    """A prompt that fills all the reserved frames has the same memory alone and in a pair."""
    full = make_prompt(8, [7] * 20, 6)  # 8 + 2 + 20 + 2 = 32 frames
    steps = 3 * CONTEXT
    solo = solo_run(full, 1, 0, steps)
    gen = make_gen(2)
    start(gen, [PROMPTS[0], full])
    for t in range(steps):
        assert_same(gen.step(HEARD[:, :, t:t + 1]), 1, solo[t])


@torch.no_grad()
def test_short_prompt_stays_pinned_for_the_whole_chat():
    """Long after the context started to slide, and while the other agent keeps being swapped."""
    frames = 5 + 2 + 3 + 2
    steps = 4 * CONTEXT
    # Alone, with a context that leaves the same room for the conversation.
    solo = solo_run(PROMPTS[0], 0, 0, steps, context=frames + WINDOW)
    gen = make_gen(2)
    start(gen, PROMPTS[:2])
    for t in range(steps):
        if t in (20, 70, 150):
            gen.restart_row(1, *PROMPTS[2], keep_history=t == 20)
        if 100 <= t < 110:
            gen.force_silence(1)
        assert_same(gen.step(HEARD[:, :, t:t + 1]), 0, solo[t])


@torch.no_grad()
@pytest.mark.parametrize("at", [5, 23, 3 * CONTEXT + 7])  # before and after the ring wraps
def test_restarting_one_row(at):
    """The restarted row starts afresh, and the other one doesn't notice."""
    end = at + WINDOW
    plain, restarted = make_gen(2), make_gen(2)
    start(plain, PROMPTS[:2])
    start(restarted, PROMPTS[:2])
    solo = solo_run(PROMPTS[2], 0, at, end)
    for t in range(end):
        if t == at:
            restarted.restart_row(0, *PROMPTS[2])
        expected = plain.step(HEARD[:, :, t:t + 1])
        actual = restarted.step(HEARD[:, :, t:t + 1])
        torch.testing.assert_close(actual[1][0][1], expected[1][0][1])
        assert torch.equal(actual[0][1], expected[0][1])
        # The first output still shows the frame before the restart, because of the delays.
        if t > at:
            assert_same(actual, 0, solo[t - at])


@torch.no_grad()
def test_new_prompt_with_the_same_memory():
    """The row changes its output but keeps its history, and the other one doesn't notice."""
    plain, swapped, fresh = make_gen(2), make_gen(2), make_gen(2)
    for gen in (plain, swapped, fresh):
        start(gen, PROMPTS[:2])
    at = 10
    for t in range(at + 5):
        if t == at:
            swapped.restart_row(0, *PROMPTS[2], keep_history=True)
            fresh.restart_row(0, *PROMPTS[2])
        text = [gen.step(HEARD[:, :, t:t + 1])[1][0] for gen in (plain, swapped, fresh)]
        torch.testing.assert_close(text[1][1], text[0][1])
        assert torch.isfinite(text[1]).all()
        if t >= at:
            assert not torch.allclose(text[1][0], text[0][0])
            assert not torch.allclose(text[1][0], text[2][0])


@torch.no_grad()
def test_forced_text_and_silence():
    gen = make_gen(2)
    start(gen, PROMPTS[:2])
    script = [0, 42, 43, 3]
    outs = []
    for t in range(8):
        if t < len(script):
            gen.force_text_token(1, script[t])
            gen.force_silence(0)
        outs.append(gen.step(HEARD[:, :, t:t + 1])[0])
    lag = max(DELAYS)
    forced = outs[lag:lag + len(script)]
    assert [out[1, 0, 0].item() for out in forced] == script
    for out in forced:
        assert out[0, :9, 0].tolist() == [3, *SILENCE_TOKENS.tolist()]


@torch.no_grad()
def test_too_long_prompt_is_refused():
    gen = make_gen(2)
    with pytest.raises(ValueError):
        start(gen, [make_prompt(5, [5] * 40, 4), PROMPTS[0]])
