"""System parameters for the sensing-aided neural receiver (SA-NRx) study."""
from dataclasses import dataclass, field


@dataclass
class SysConfig:
    # OFDM grid (one 5G NR slot, 6 resource blocks)
    n_sc: int = 72                  # subcarriers
    n_sym: int = 14                 # OFDM symbols per slot
    scs: float = 30e3               # subcarrier spacing [Hz]
    cp_ratio: float = 0.07          # cyclic prefix / symbol length
    fc: float = 3.5e9               # carrier [Hz]
    n_rx: int = 4                   # base-station antennas (ULA, half-wavelength)
    bits_per_sym: int = 4           # 16-QAM

    # DMRS-like pilot symbols (full-band pilots on these OFDM symbols)
    pilots_dense: tuple = (2, 5, 8, 11)
    pilots_sparse: tuple = (2,)
    pilots_mid: tuple = (2, 11)     # two symbols: enough to see the phase rotate across the slot

    # multipath
    min_paths: int = 2
    max_paths: int = 6
    max_delay: float = 1.5e-6       # [s]
    delay_decay: float = 0.4e-6     # power-delay decay constant [s]
    max_aoa_deg: float = 60.0

    # sensing error model at error scale s = 1 (scales linearly with s)
    sens_sigma_delay: float = 30e-9     # [s]
    sens_sigma_doppler: float = 15.0    # [Hz]
    sens_sigma_aoa_deg: float = 2.0     # [deg]
    sens_p_miss: float = 0.10           # prob. a path is missed
    sens_p_false: float = 0.25          # prob. one false path is added
    max_sensed: int = 8                 # padded number of sensed paths

    @property
    def sym_time(self) -> float:
        return (1.0 + self.cp_ratio) / self.scs

    @property
    def wavelength(self) -> float:
        return 3e8 / self.fc

    def pilots(self, kind: str) -> tuple:
        """OFDM symbols that carry pilots. kind = 'sparse' | 'mid' | 'dense', optionally with a
        frequency comb suffix '-c<n>' (pilots on every n-th subcarrier only, e.g. 'mid-c2')."""
        base = kind.split("-c")[0]
        return {"dense": self.pilots_dense, "mid": self.pilots_mid, "sparse": self.pilots_sparse}[base]

    def comb(self, kind: str) -> int:
        return int(kind.split("-c")[1]) if "-c" in kind else 1

    def pilot_overhead(self, kind: str) -> float:
        return len(self.pilots(kind)) * len(range(0, self.n_sc, self.comb(kind))) / (self.n_sym * self.n_sc)
