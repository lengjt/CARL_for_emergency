"""Paired ordinal noise with legacy draw sequence; never seed anew per query."""
import hashlib
import torch


def digest(state):
    return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()


class OrdinalNoise:
    def __init__(self, model, calls=149):
        self.device = torch.device(model.device)
        self.cpu = torch.get_rng_state().clone()
        self.shape = (1, model.action_num, model.planner_params['action_len'], model.planner_params['state_dim'])
        generator = torch.Generator(device=self.device)
        generator.set_state(torch.cuda.get_rng_state(self.device))
        self.states, self.noise_hashes = [], []
        for _ in range(calls):
            self.states.append(generator.get_state().clone())
            noise = torch.randn(self.shape, device=self.device, generator=generator)
            self.noise_hashes.append(digest(noise))
        self.states.append(generator.get_state().clone())
        self.records = []

    def call(self, ordinal, infer, *args, **kwargs):
        if ordinal >= len(self.states) - 1:
            raise RuntimeError('Unexpected replan count')
        with torch.random.fork_rng(devices=[self.device.index or 0]):
            torch.set_rng_state(self.cpu)
            torch.cuda.set_rng_state(self.states[ordinal], self.device)
            output = infer(*args, **kwargs)
            assert torch.equal(torch.get_rng_state(), self.cpu), 'Unexpected CPU randomness'
            assert torch.equal(torch.cuda.get_rng_state(self.device), self.states[ordinal + 1]), 'Unexpected sampling draw count'
        self.records.append({'ordinal': ordinal, 'rng_state_sha256': digest(self.states[ordinal]),
                             'gaussian_noise_sha256': self.noise_hashes[ordinal]})
        return output
