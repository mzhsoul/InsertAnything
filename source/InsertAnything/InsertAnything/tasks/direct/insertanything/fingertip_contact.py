"""Read the combined normal and friction forces acting on both fingertips."""

import torch


class BilateralFingertipContact:
    """Read peg contact reactions for two fingertip filters per environment."""

    def __init__(self, sensor, num_envs: int, dt: float):
        self.sensor = sensor
        self.view = sensor.contact_physx_view
        self.num_envs = num_envs
        self.dt = dt
        if self.view.sensor_count != num_envs or self.view.filter_count != 2:
            raise ValueError("Expected one peg body and two fingertip filters per environment.")

        # The contact sensor reserves 256 data entries per peg body.
        self.slots = torch.arange(128, device=sensor.device)

    def read_world(self) -> torch.Tensor:
        """Return the two fingertips' net reaction force in world axes."""
        normal_on_peg = self.sensor.data.force_matrix_w[:, 0].sum(dim=1)
        forces, _, counts, starts = self.view.get_friction_data(self.dt)
        counts = counts.reshape(-1).long()
        starts = starts.reshape(-1).long()
        if torch.any(counts > self.slots.numel()):
            raise RuntimeError("Fingertip contact exceeds the friction reporting capacity.")
        if forces.shape[0] == 0:
            if torch.any(counts):
                raise RuntimeError("The friction reporting buffer is empty.")
            return -normal_on_peg

        valid = self.slots.unsqueeze(0) < counts.unsqueeze(1)
        indices = starts.unsqueeze(1) + self.slots.unsqueeze(0)
        if torch.any(valid & ((indices < 0) | (indices >= forces.shape[0]))):
            raise RuntimeError("The friction reporting buffer is incomplete.")
        entries = forces[torch.where(valid, indices, 0)]
        friction_on_peg = torch.where(valid.unsqueeze(-1), entries, 0.0).sum(dim=1)
        friction_on_peg = friction_on_peg.reshape(self.num_envs, 2, 3).sum(dim=1)
        # The sensor reports force on the peg; the fingertips experience the reaction.
        return -(normal_on_peg + friction_on_peg)
