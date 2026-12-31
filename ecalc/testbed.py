"""
Testbed
"""
import dataclasses
import json
import math
import pathlib
import time
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import pyvisa
from pyvisa.resources.tcpip import TCPIPInstrument
from zeus.monitor import ZeusMonitor
from zeus.profile import TrialResult


@dataclasses.dataclass
class WaveformParams:
    """Dataclass that represents waveform 
    parameters returned by RIGHOL MHO900 oscilloscope
    """
    format: int
    type: int
    points: int
    count: int
    x_increment: float
    x_origin: float
    x_reference: float
    y_increment: float
    y_origin: float
    y_reference: float

    @classmethod
    def from_preamble(cls, preamble: str):
        preamble_list = preamble.split(",")
        return cls(
            int(preamble_list[0]), int(preamble_list[1]), int(preamble_list[2]), int(preamble_list[3]),
            float(preamble_list[4]), float(preamble_list[5]), float(preamble_list[6]),
            float(preamble_list[7]), float(preamble_list[8]), float(preamble_list[9])
        )


@dataclasses.dataclass
class Waveform:
    """Dataclass that represents waveform
    acquired with RIGHOL MHO900 oscilloscope
    and acquisition parameters
    """
    waveform: npt.NDArray
    params: WaveformParams


@dataclasses.dataclass
class Measurements:
    """Dataclass that represents measurement from testbed"""
    time: float
    total_energy: float
    waveforms: list[Waveform]


class TestbedMonitor:
    """Represents ML2P testbed instrumented 
    with Rigol MHO934 oscilloscope
    """
    def __init__(
        self,
        resource_str: str = 'TCPIP::192.168.1.177::INSTR',
        timeout: int = 60000,
        probe_channel: int = 4,
        volts_per_amp: float = 0.01,
        timebase_scale: float = 0.01,
        mdepth: str = "1e6",
        voltage: float = 12.0,
        voltage_channel: int | None = None,
        threshold: float = 4.5,
        cal_factor: float = 1.0,
    ):
        """Get :class:`pyvisa.resources.Resource instance that represents oscilloscope
        
        Parameters
        -----------
        resource_str: str
            Default is ``'TCPIP::192.168.1.177::INSTR'``.
        timeout: int
            Timeout for calls. Default is 60000.

        Returns
        -------
        oscope: pyvisa.resources.tcpip.TCPIPInstrument
        """
        # --- save args as attrs
        self.resource_str = resource_str
        self.timeout = timeout
        self.probe_channel = probe_channel
        self.volts_per_amp = volts_per_amp
        self.timebase_scale = timebase_scale
        self.mdepth = mdepth
        self.voltage = voltage
        self.voltage_channel = voltage_channel
        self.threshold = threshold
        self.cal_factor = cal_factor

        # ---- set up oscilloscope
        rm = pyvisa.ResourceManager()
        self.oscope: TCPIPInstrument = rm.open_resource(resource_str)
        self.oscope.timeout = timeout
        self.oscope.write(":WAVeform:MODE RAW")
        self.oscope.write(":WAVeform:FORMat BYTE")
        # FIXME should we have properties on the class for timebase_scale/mdepth with setters/getters?
        # Might as well commit to the OOP bit 
        self.oscope.write(f":TIMebase:MAIN:SCALe {timebase_scale}")
        # FIXME use Literal typing with MDEPTH to spell out valid values?
        self.oscope.write(f":ACQ:MDEPTH {mdepth}")

        # ---- Set up channel on oscilloscope for recording with current probe
        self.oscope.write(f":CHANnel{probe_channel}:DISPlay ON")
        self.oscope.write(f":CHANnel{probe_channel}:COUPling DC")
        self.oscope.write(f":CHANnel{probe_channel}:IMPedance OMEG")
        self.oscope.write(f":CHANnel{probe_channel}:UNITs AMPere")
        self.oscope.write(f":CHANnel{probe_channel}:PROBe {volts_per_amp}")

        if voltage_channel is not None:
            # FIXME do voltage channel set-up
            pass

    @property
    def cal_factor(self):
        return self._cal_factor

    @cal_factor.setter
    def cal_factor(self, cal_factor: float):
        self._cal_factor = cal_factor

    def get_channel_waveform(
            self, ch_num: int | None = None
        ) -> Waveform:
        if ch_num is None:
            ch_num = self.probe_channel

        self.oscope.write(f":WAVeform:SOURce CHAN{ch_num}")
        params = WaveformParams.from_preamble(self.oscope.query(":WAVeform:PREamble?"))
        self.oscope.write(":WAVeform:DATA?")
        raw_data = self.oscope.read_raw()
        header_len = 2 + int(chr(raw_data[1]))
        wave_bytes = np.frombuffer(raw_data[header_len:-1], dtype=np.uint8)
        wave_arr = (wave_bytes.astype(np.float64) - params.y_reference - params.y_origin) * params.y_increment
        return Waveform(wave_arr, params)

    def run_iterations(
        self,
        target_function: Callable[[], Any],
        iterations: int,
        measurement_duration: float,
    ) -> Measurements:
        duration_per_iter = measurement_duration / iterations

        waveforms: list[Waveform] = []
        # iters_total_time = 0.0
        for iter_num in range(iterations):
            # iter_start = time.perf_counter()
            # FIXME: make this into a method?
            # FIXME: not sure how many of these SCPI commands are superstitious
            self.oscope.write(":CLEar")
            self.oscope.query("*OPC?")
            self.oscope.write(":SINGle")
            self.oscope.query("*OPC?")
            self.oscope.write(":TFORCe")
            self.oscope.query("*OPC?")
            target_function()
            time.sleep(duration_per_iter)
            waveforms.append(
                self.get_channel_waveform()
            )
            # iter_stop = time.perf_counter()
            # iter_dur = iter_stop - iter_start
            # iters_total_time += iter_dur
            # print(
            #     f"Finished iter: {iter_num}/{iterations} ({(iter_num / iterations) * 100.0:.2f}%). "
            #     f"Time: {iter_dur:.2f}. Total time: {iters_total_time:.2f}",
            #     end="", flush=True
            # )

        # FIXME: also make this a method?
        # print("computing energy")
        total_time = 0.0
        total_energy = 0.0
        for waveform in waveforms:
            current = waveform.waveform
            dt = waveform.params.x_increment
            n_pts = current.shape[0]
            t = np.arange(n_pts) * dt
            gt_thresh = current > self.threshold
            power = current[gt_thresh] * self.voltage
            dur = t[gt_thresh].max() - t[gt_thresh].min()
            total_time += dur
            energy = float(np.trapezoid(power, dx=dt))
            total_energy += energy

        # print("finished measurement")
        return Measurements(total_time, total_energy, waveforms)

    def calibrate(self, max_err: float = 0.01):
        self.oscope.write(":CLEar")
        self.oscope.query("*OPC?")
        self.oscope.write(":SINGle")
        self.oscope.query("*OPC?")
        self.oscope.write(":TFORCe")
        self.oscope.query("*OPC?")

        probe_waveform: Waveform = self.get_channel_waveform()
        v_est = probe_waveform.waveform * self.volts_per_amp
        voltage_waveform: Waveform = self.get_channel_waveform(self.voltage_channel)
        v_ref = voltage_waveform.waveform
        mean_err = np.mean(
            np.abs(v_est - v_ref)
        ).item()

        if not (mean_err < max_err):
            raise ValueError(
                f"Mean error in estimated voltage, {mean_err:.3f}, was not less than `max_err` parameter, {max_err:.3f}"
            )

        self.cal_factor = np.mean(v_ref / v_est)

    def to_dict(self) -> dict:
        return dict(
            resource_str=self.resource_str,
            timeout=self.timeout,
            probe_channel=self.probe_channel,
            volts_per_amp=self.volts_per_amp,
            timebase_scale=self.timebase_scale,
            mdepth=self.mdepth,
            voltage=self.voltage,
            voltage_channel=self.voltage_channel,
            threshold=self.threshold,
            cal_factor=self.cal_factor,
        )

    def to_json(self, json_path: str):
        with pathlib.Path(json_path).open("w") as fp:
            json.dump(
                self.to_dict(), fp, indent=4
            )

    @classmethod
    def from_json(cls, json_path: str):
        with pathlib.Path(json_path).open("r") as fp:
            kwargs = json.load(fp)
        return cls(**kwargs)


# FIXME: add testbed args here
def make_testbed_monitor() -> TestbedMonitor:
    return TestbedMonitor()


def _run_trial(
    target_function: Callable[[], Any],
    testbed_monitor: TestbedMonitor,
    cooldown_duration: float,
    measurement_duration: float,
    num_warmup_iterations: int,
    iteration_duration: float,
) -> TrialResult:
    """Execute one trial: cooldown -> warmup -> measure."""
    from zeus.utils.framework import all_reduce, get_world_size  #, sync_execution

    iterations = max(1, math.ceil(measurement_duration / iteration_duration))

    if cooldown_duration > 0:
        time.sleep(cooldown_duration)

    for _ in range(num_warmup_iterations):
        target_function()
    # sync_execution(zeus_monitor.gpu_indices, sync_with=zeus_monitor.sync_with)

    # FIXME: insert temperature readings from thermal coupler here
    # temperature_before = _read_avg_gpu_temperature(zeus_monitor)

    measurements: Measurements = testbed_monitor.run_iterations(
        target_function, iterations, measurement_duration
    )
    # FIXME: insert temperature readings from thermal coupler here
    # temperature_after = _read_avg_gpu_temperature(zeus_monitor)

    [total_energy] = all_reduce([measurements.total_energy], "sum")
    [total_time] = all_reduce([measurements.time], "max")
    # FIXME: insert temperature readings from thermal coupler here
    # [temp_before_sum] = all_reduce([temperature_before], "sum")
    # [temp_after_sum] = all_reduce([temperature_after], "sum")
    world_size = get_world_size()

    return TrialResult(
        energy_per_iter=total_energy / iterations,
        time_per_iter=total_time / iterations,
        total_energy=total_energy,
        total_time=total_time,
        iterations=iterations,
        # temperature_before=temp_before_sum / world_size,
        # temperature_after=temp_after_sum / world_size,
        # FIXME: replace dummy temperature value
        temperature_before=75.0,
        temperature_after=75.0,
    )


def _calibrate_iteration_duration(
    target_function: Callable[[], Any],
    zeus_monitor: ZeusMonitor,
    num_warmup_iterations: int,
    num_calibration_iterations: int,
) -> float:
    """Warm up *target_function* and measure per-iteration execution time."""
    from zeus.utils.framework import all_reduce, sync_execution

    for _ in range(num_warmup_iterations):
        target_function()

    sync_execution(zeus_monitor.gpu_indices, sync_with=zeus_monitor.sync_with)
    start = time.monotonic()
    for _ in range(num_calibration_iterations):
        target_function()
    sync_execution(zeus_monitor.gpu_indices, sync_with=zeus_monitor.sync_with)
    elapsed = time.monotonic() - start

    iteration_duration = elapsed / num_calibration_iterations
    [iteration_duration] = all_reduce([iteration_duration], "max")
    # logger.info("Calibrated iteration duration: %.3f ms", iteration_duration * 1000)
    return iteration_duration


def testbed_measure(
    target_function: Callable[[], Any],
    monitor: ZeusMonitor,
    testbed_monitor: TestbedMonitor,
    measurement_duration: float,
    cooldown_duration: float,
    num_warmup_iterations: int = 10,
    num_calibration_iterations: int = 100,
    warmup_settle_duration: float | None = None,
) -> TrialResult:
    """Run a single energy measurement trial.

    Args:
        target_function: Callable to profile (invoked with no arguments).
        testbed_monitor: [`TestbedMonitor`][TestbedMonitor] instance.
        measurement_duration: Target measurement window length (seconds).
        cooldown_duration: Idle time before the measurement (seconds).
        num_warmup_iterations: Warm-up iterations before the measurement.
        num_calibration_iterations: Iterations used to estimate per-iteration time.
        warmup_settle_duration: Time to run the workload before the measurement
            (seconds). If specified, overrides `num_warmup_iterations` for the
            measurement, while calibration still uses it.
    """
    if warmup_settle_duration is not None and warmup_settle_duration < 0:
        raise ValueError("warmup_settle_duration must be non-negative")

    iteration_duration = _calibrate_iteration_duration(
        target_function, monitor, num_warmup_iterations, num_calibration_iterations
    )

    if warmup_settle_duration is not None:
        num_warmup_iterations = max(1, math.ceil(warmup_settle_duration / iteration_duration))

    return _run_trial(
        target_function=target_function,
        testbed_monitor=testbed_monitor,
        cooldown_duration=cooldown_duration,
        measurement_duration=measurement_duration,
        num_warmup_iterations=num_warmup_iterations,
        iteration_duration=iteration_duration,
    )
