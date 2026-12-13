"""Optional OpenCL storage and launch layout for the Marmousi experiment.

This subclass is local to the example. It relies on the current propagator's
private replay hooks. Run verify_replay on each device before a long experiment.
"""

import numpy as np
import pyopencl as cl
from pyfwi_acoustic import WavePropagator


def _row_major_launch(kernel):
    def launch(queue, size, local, *args):
        if len(size) == 1:
            return kernel(queue, size, local, *args)
        # Map dimension 0 to adjacent x samples in each row. The kernels guard
        # the extra work items needed to fill the last 32 x 4 work-group.
        nz, nx = map(int, size)
        return kernel(queue, ((nx + 31) // 32 * 32, (nz + 3) // 4 * 4), (32, 4), *args)

    return launch


class DeviceReplay(WavePropagator):
    """Use the package's kernels and reverse loops. Keep one replay interval on device."""

    def kernel_caller(self):
        # Only change the ordering of the independent work items in the 2D grid.
        sources = super().kernel_caller()
        depth, width = (
            "const int i = get_global_id(0)",
            "const int j = get_global_id(1)",
        )
        # The axis swap must match _row_major_launch in every 2D kernel.
        # Reject an unfamiliar source layout before rewriting any indices.
        if any(
            not src.count(depth)
            or src.count(depth) != src.count(width)
            or src.count(width) != src.count("get_global_id(1)")
            for src in sources
        ):
            raise RuntimeError("Unexpected OpenCL layout. Select fast=False.")
        return tuple(
            src.replace(depth, "const int i = get_global_id(1)").replace(
                width, "const int j = get_global_id(0)"
            )
            for src in sources
        )

    def _create_kernel_objects(self):
        super()._create_kernel_objects()
        for key, kernel in list(vars(self).items()):
            if isinstance(kernel, cl.Kernel):
                setattr(self, key, _row_major_launch(kernel))
        self._slots = {}

    def _slots_for(self, name):
        if name not in self._slots:
            # Checkpoint gaps can differ by one step. Reserve both endpoints of
            # the longest interval and reuse these buffers across shots.
            count = int(np.diff(self.chp).max()) + 1
            self._slots[name] = [
                cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size=int(self.p_b.size))
                for _ in range(count)
            ]
        return self._slots[name]

    def _replay(self, shot, left, right, second):
        # The in-order queue finishes consuming each interval before it is reused.
        fields = ("p", "vx", "vz")
        if second:
            fields += ("mup", "muvx", "muvz")
        cache = {f: self._slots_for(f) for f in fields}
        # Sparse checkpoints stay on the host. Load the left endpoint once,
        # then keep each reconstructed state on the device for the reverse loop.
        self._checkpoint_load(shot, int(np.searchsorted(self.chp, left)), fields)
        for index, step in enumerate(range(left, right + 1)):
            # Save the state before source injection, as in the forward pass.
            for field in fields:
                cl.enqueue_copy(
                    self.queue, cache[field][index], self._buffer_from_field_name(field)
                )
            if step == right:
                break
            if self._is_coarse_step(step):
                self._WavePropagator__injSrc(np.int32(step // self.dt_scale), shot)
            self._WavePropagator__update_fwd(np.int32(1))
            if second:
                # The second-order field mu needs the updated velocity at step + 1.
                self._mu_step(np.int32(1))
                self._mu_source(shot, step + 1)
        return cache

    def _replay_interval_first_order(self, s, t0, t1):
        return self._replay(s, t0, t1, False)

    def _replay_interval_second_order(self, s, t0, t1):
        return self._replay(s, t0, t1, True)

    def _copy_host_field_to_device(self, name, value):
        # The inherited reverse loop uses this hook for both replay buffers
        # and ordinary host arrays. Keep buffer-to-buffer copies on the device.
        if isinstance(value, cl.Buffer):
            cl.enqueue_copy(self.queue, self._buffer_from_field_name(name), value)
        else:
            super()._copy_host_field_to_device(name, value)


def verify_replay(platform, device, density_sampling="node"):
    """Compare both stencil orders with host replay on a small two-shot survey."""
    from pyfwi_acoustic import Source

    rng = np.random.default_rng(25)
    shape = (33, 65)
    model = dict(
        vp=rng.uniform(1500.0, 3000.0, shape).astype("f"),
        rho=rng.uniform(1500.0, 2000.0, shape).astype("f"),
    )
    source = Source(np.array([[100.0, 20.0], [500.0, 20.0]]), 20.0, 0.001)
    source.delta()
    source.w *= 1e-6
    receivers = np.array(
        [[100.0, 20.0], [120.0, 40.0], [280.0, 40.0], [500.0, 40.0], [180.0, 40.0]]
    )

    def evaluate(engine, config):
        wave = engine(config, source, receivers, shape, chpr=6)
        data = wave.forward_modeling(model)["p"]
        # Zero observations give a reproducible residual of -predicted pressure.
        gradient = wave.gradient({"p": -data})
        outer = wave.gradient_second_order({"p": -data}, gradient["vp"])
        return dict(
            data=data,
            J_vp=gradient["vp"],
            J_rho=gradient["rho"],
            Phi_vp=outer["vp"],
            Phi_rho=outer["rho"],
        )

    errors = {}
    for order in (4, 8):
        config = dict(
            dt=0.001,
            t=0.032,
            dh=20.0,
            sdo=order,
            density_sampling=density_sampling,
            npml=8,
            pmlR=1e-6,
            platform=platform,
            device=device,
        )
        expected = evaluate(WavePropagator, config)
        actual = evaluate(DeviceReplay, config)
        for key, value in expected.items():
            norm = np.linalg.norm(value)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError(f"Unusable reference for order {order}, {key}")
            err = float(np.linalg.norm(actual[key] - value) / norm)
            if not np.isfinite(err) or err > 1e-5:
                raise ValueError(f"Replay check failed for order {order}, {key}: {err}")
            errors[f"sdo{order}_{key}"] = err
    return errors
