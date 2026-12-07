"""DiffusionPolicyServer.predict's chunk-smoothing options, on a small stand-in policy."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from diffusion_policy.policy.diffusion_unet_timm_policy import DiffusionUnetTimmPolicy  # noqa: E402

from solarian_diffusion.policy_server import DiffusionPolicyServer  # noqa: E402

HORIZON, ACTION_DIM = 8, 3


class _Identity:
    def normalize(self, x):
        return x

    def unnormalize(self, x):
        return x


class _Normalizer(_Identity):
    def normalize(self, obs):
        return obs

    def __getitem__(self, key):
        return _Identity()


class _Denoiser(torch.nn.Module):
    """Predicts noise from the trajectory and the observation, differentiably in both."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.mix = torch.nn.Parameter(0.1 * torch.randn(ACTION_DIM, ACTION_DIM, generator=generator))

    def forward(self, x, t, local_cond=None, global_cond=None):
        return x @ self.mix + global_cond.mean(dim=-1)[:, None, None]


class _Policy(torch.nn.Module):
    action_horizon = HORIZON
    action_dim = ACTION_DIM
    conditional_sample = DiffusionUnetTimmPolicy.conditional_sample

    def __init__(self):
        super().__init__()
        self.model = _Denoiser()
        self.noise_scheduler = diffusers.DDIMScheduler(
            num_train_timesteps=100, prediction_type="epsilon", clip_sample=True
        )
        self.num_inference_steps = 8
        self.normalizer = _Normalizer()
        self.kwargs = {}

    @property
    def device(self):
        return torch.device("cpu")

    @property
    def dtype(self):
        return torch.float32

    def obs_encoder(self, nobs):
        image = nobs["camera0_rgb"]
        return image.reshape(image.shape[0], -1)

    def reset(self):
        pass


@pytest.fixture
def server():
    server = DiffusionPolicyServer("unused.ckpt", num_inference_steps=8)
    server.policy = _Policy()
    server.device = torch.device("cpu")
    server.reset()
    return server


def _obs(seed: int, dtype=np.float32) -> dict:
    image = np.random.default_rng(seed).integers(0, 256, size=(1, 3, 4, 4))
    if dtype == np.uint8:
        return {"camera0_rgb": image.astype(np.uint8)}
    return {"camera0_rgb": (image / 255.0).astype(dtype)}


def _prev() -> np.ndarray:
    return np.tile(np.linspace(-0.5, 0.5, HORIZON)[:, None], (1, ACTION_DIM)).astype(np.float32)


def test_episode_noise_starts_every_chunk_from_the_same_noise(server):
    def twice(noise):
        return [server.predict(_obs(1), noise=noise)["action"] for _ in range(2)]

    fresh = twice("fresh")
    episode = twice("episode")
    assert not np.allclose(*fresh)
    np.testing.assert_array_equal(*episode)


def test_episode_noise_repeats_across_episodes(server):
    """reset reseeds torch, so a rerun of a session reproduces its chunks."""
    first = server.predict(_obs(1), noise="episode")["action"]
    server.predict(_obs(1))
    server.reset()
    np.testing.assert_array_equal(server.predict(_obs(1), noise="episode")["action"], first)


def test_a_uint8_image_is_the_same_observation_in_a_quarter_of_the_bytes(server):
    as_float = server.predict(_obs(2), noise="episode")["action"]
    as_uint8 = server.predict(_obs(2, np.uint8), noise="episode")["action"]
    np.testing.assert_allclose(as_uint8, as_float, atol=1e-6)


def test_candidates_keep_the_chunk_closest_to_the_one_executing(server):
    result = server.predict(_obs(3), prev_action=_prev(), inference_delay=2, prefix_horizon=6,
                            masking="off", candidates=6)
    costs = result["info"]["bid_costs"]
    assert len(costs) == 6
    assert result["info"]["bid_choice"] == int(np.argmin(costs))
    assert min(costs) < np.mean(costs)


def test_candidates_need_a_chunk_to_compare_with(server):
    with pytest.raises(ValueError, match="prev_action"):
        server.predict(_obs(3), candidates=4)


def test_inpainting_lands_the_committed_prefix_on_the_chunk_executing(server):
    prev = _prev()
    free = server.predict(_obs(5), noise="episode")["action"]
    result = server.predict(_obs(5), prev_action=prev, inference_delay=3, prefix_horizon=6,
                            masking="inpaint_hard", noise="episode")
    np.testing.assert_allclose(result["action"][:3], prev[:3], atol=1e-4)
    assert result["info"]["rtc_frozen_residual"] < 1e-4
    # Past the prefix the model still decides.
    assert not np.allclose(result["action"][6:], prev[6:], atol=1e-3)
    assert np.abs(free[:3] - prev[:3]).max() > 0.05


def test_rtc_and_candidates_combine(server):
    result = server.predict(_obs(4), prev_action=_prev(), inference_delay=2, prefix_horizon=6,
                            masking="soft", candidates=3, noise="episode")
    assert result["action"].shape == (HORIZON, ACTION_DIM)
    assert {"rtc_frozen_residual", "bid_choice"} <= set(result["info"])


def test_steps_are_overridden_for_one_chunk_only(server):
    server.predict(_obs(5), num_inference_steps=2)
    assert server.policy.num_inference_steps == 8
