import numpy as np

"""
Rock-physics utilities.

Provides mappings between:
1. Elastic Parameters (Vp, Vs, Density) <-> Moduli (Lambda, Mu, Bulk)
2. Petrophysical Parameters (Porosity, Clay, Saturation) <-> Elastic Parameters
"""


class Density:
    """Methods to estimate density from velocity or rock properties."""

    def __init__(self):
        pass

    def gardner(self, vp, units="metric"):
        """
        gardner method to estimate the density

        This method estimate density of a model based on P-wave velocity. It
        uses the Gardner's equation: rho = alpha * vp^0.25.

        Metric:
            vp in m/s, rho in kg/m³, a = 310
            Imperial:
            vp in ft/s, rho in lb/ft³; coefficient converted from the SI relation.

        Args:
            vp (float/ndarray): P-wave velocity
            units (str, optional): Specify the system of the units fo measurements (Metric or Imperial) . Defaults to "metric".

        Returns:
            rho: density in kg/m³ (Metric) or lb/ft³ (Imperial)
        """

        if units in ("metric", "m", "m/s"):
            coeff = 310.0
        elif units in ("imperial", "ft", "ft/s"):
            coeff = 310.0 * 0.3048**0.25 / 16.01846337396014
        else:
            raise ValueError("units must be metric or imperial.")
        rho = coeff * (vp**0.25)

        # return rho
        return np.asarray(rho, dtype=np.float32)

    @staticmethod
    def effective_density(phi, rho_f, rho_s):
        return rho_f * phi + rho_s * (1 - phi)

    @staticmethod
    def fluid(r_hydro, rho_w, sw):
        """Calculate fluid density (Mix of Hydrocarbon and Water)."""
        sh = 1 - sw
        rho_f = rho_w * sw + r_hydro * sh
        return rho_f

    @staticmethod
    def matrix(rho_clay, cc, rho_q, **kwargs):
        """Calculate matrix (grain) density (Mix of Clay and Quartz)."""
        q = 1 - cc
        rho_m = rho_clay * cc + rho_q * q
        return rho_m

    def rho_from_pcs(self, rho_c, rho_q, rho_w, rho_g, cc, sw, phi):
        """
        Calculate density from Porosity, clay content, and water Saturation.

        Args:
            rho_c:
                Density of clay
            rho_q:
                Density of quartz
            rho_w:
                Density of water
            rho_g:
                Density of gas
            cc:
                clay content
            sw:
                water saturation
            phi:
                Porosity

        Returns
        --------
        rho: float
            Effective density
        """
        rho_s = self.matrix(rho_c, cc, rho_q)
        rho_f = self.fluid(rho_g, rho_w, sw)
        rho = self.effective_density(phi, rho_f, rho_s)

        # return rho.astype(np.float32)
        return np.asarray(rho, dtype=np.float32)


class ShearVelocity:
    """Methods to estimate S-wave velocity."""

    def __init__(self):
        pass

    def poisson_ratio_vs(self, vp, sigma=0.25):
        """
        Calculate Vs from Vp using a constant Poisson's ratio (sigma).
        Default sigma=0.25 implies Vs = Vp / sqrt(3).
        """
        vs = vp * np.sqrt((0.5 - sigma) / (1.0 - sigma))
        # return vs.astype(np.float32)
        return np.asarray(vs, dtype=np.float32)

    def Han(self, phi, cc, **kwargs):
        """Estimate Vs using Han's empirical relation."""
        # Safely pass kwargs down to global Han
        _, vs = Han(phi, cc, **kwargs)
        # return vs
        return np.asarray(vs, dtype=np.float32)


class Mu:
    """Methods for Shear Modulus (Mu)."""

    def __init__(self):
        pass

    def vs_rho(self, vs, rho=None):
        """Generate mu; mu = rho * vs^2"""
        if rho is None:
            if isinstance(vs, dict):
                rho = vs.get("rho")
                vs = vs.get("vs")
            else:
                raise ValueError("Density (rho) must be provided to calculate Mu.")

        mu = (vs**2) * rho
        # return mu
        return np.asarray(mu, dtype=np.float32)


class Lamb:
    """Methods for Lame Parameter (Lambda)."""

    def __init__(self):
        pass

    def vp_rho_mu(self, rho, vp=None, mu=None):
        """Calculate Lambda = rho * vp^2 - 2*mu"""

        # CHECK IF THERE IS NO MU BUT MODEL HAS VS, CREATE MU BASED ON THE VS AND THEN GENERATE MU
        if vp is None or mu is None:
            if isinstance(rho, dict):
                vp = rho.get("vp")
                mu = rho.get("mu")
                rho_val = rho.get("rho")
            else:
                raise ValueError("Vp and Mu are required to calculate Lambda.")
        else:
            rho_val = rho

        lam = rho_val * (vp**2) - 2 * mu
        # return lam
        return np.asarray(lam, dtype=np.float32)


class p_velocity:
    """Methods for P-wave Velocity."""

    def __init__(self):
        pass

    def lam_mu_rho(self, lam, mu, rho):
        vp = np.sqrt((lam + 2 * mu) / rho)
        # return vp
        return np.asarray(vp, dtype=np.float32)

    def Han(self, phi, cc, **kwargs):
        """Han calculates vp based on Han empirical model."""
        # Pass kwargs to global Han function
        vp, _ = Han(phi, cc, **kwargs)
        # return vp
        return np.asarray(vp, dtype=np.float32)

    @staticmethod
    def gardner(rho, units="metric"):
        """
        Inverse Gardner relation: Estimate Vp from Rho.

        Metric:
            rho [kg/m^3], vp [m/s], rho = 310 * vp^0.25
        Imperial:
            rho [lb/ft^3], vp [ft/s], with the same relation converted from SI.
        """
        if units in ("metric", "m", "m/s"):
            coeff = 310.0
        elif units in ("imperial", "ft", "ft/s"):
            coeff = 310.0 * 0.3048**0.25 / 16.01846337396014
        else:
            raise ValueError("units must be metric or imperial.")
        vp = (rho / coeff) ** 4
        return np.asarray(vp, dtype=np.float32)


# -----------------------------------------------------------------------------
# Empirical & Physics Models
# -----------------------------------------------------------------------------
def Han(phi, cc, a1=5.5, a2=6.9, a3=2.2, b1=3.4, b2=4.7, b3=1.8):
    """
    Han estimates velocity based on porosity and clay content
    Vp = a1 - a2*phi - a3*cc
    Vs = b1 - b2*phi - b3*cc

    Han found empirical regressions relating ultrasonic (laboratory) velocities to porosity and clay content

    Args:
        phi ([type]): [porosity
        cc ([type]): clay content
        a1 (float, optional): Constant value for Vp. Defaults to 5.5.
        a2 (float, optional): Constant value for Vp. Defaults to 6.9.
        a3 (float, optional): Constant value for Vp. Defaults to 2.2.
        b1 (float, optional): Constant value for Vs. Defaults to 3.4.
        b2 (float, optional): Constant value for Vs. Defaults to 4.7.
        b3 (float, optional): Constant value for Vs. Defaults to 1.8.

    Returns:
        vp: P-wave velocity (km/s)
        vs = S-wave velocity (km/s)
    References:
        1. Hu et al, 2021, Direct updating of rock-physics properties using elastice full-waveform inversion
        2. Mavko, G., Mukerji, T., & Dvorkin, J., 2020, The rock physics handbook. Cambridge university press.
    """

    vp = a1 - a2 * phi - a3 * cc
    vs = b1 - b2 * phi - b3 * cc

    vp = np.asarray(vp, dtype=np.float32)
    vs = np.asarray(vs, dtype=np.float32)

    return vp, vs


def reverse_Han(vp, vs, a1=5.5, a2=6.9, a3=2.2, b1=3.4, b2=4.7, b3=1.8):
    """
    Invert Han's relation to find Porosity (phi) and Clay Content (cc)
    given Vp and Vs. Solves the linear system per grid point.
    """
    vp, vs = np.broadcast_arrays(
        np.asarray(vp, dtype=float), np.asarray(vs, dtype=float)
    )
    determinant = a2 * b3 - a3 * b2
    if np.isclose(determinant, 0):
        raise ValueError("Han coefficients define a singular inverse relation.")
    rhs1, rhs2 = a1 - vp, b1 - vs
    return (rhs1 * b3 - a3 * rhs2) / determinant, (a2 * rhs2 - b2 * rhs1) / determinant


def _normalize_porosity(phi, units="auto"):
    """Normalize a whole array; auto interprets max > 1 as percent, including zeros.

    Mixed units cannot be inferred reliably. Use explicit fraction/percent units
    when values below one could mean either convention.
    """
    phi = np.asarray(phi, dtype=float)
    if not np.isfinite(phi).all() or np.any(phi < 0):
        raise ValueError("Porosity must be finite and non-negative.")
    if units not in ("auto", "fraction", "percent"):
        raise ValueError("Porosity units must be auto, fraction, or percent.")
    percent = units == "percent" or (units == "auto" and np.any(phi > 1))
    result = phi / 100 if percent else phi
    if np.any(result > 1):
        raise ValueError("Porosity exceeds 100%.")
    return result


def drained_moduli(phi, k_s, g_s, cs, porosity_units="auto"):
    """
    Computes effective drained moduli Kd and Gd (Dupuy et al., 2016).

    Parameters
    ----------
    phi : float
        Porosity
    k_s : float
        Solid bulk modulus
    g_s : float
        Solid shear modulus
    cs : float
        general consolidation parameter

    Returns
    -------
    k_d : float
        Effective drained bulk modulus

    g_d : float
        Effective drained shear modulus

    References
    ----------
    Dupuy et al., 2016, Estimation of rock physics properties from seismic attributes — Part 1: Strategy and sensitivity analysis,
    Geophysics
    """
    # phi = np.asarray(phi, dtype=np.float32)
    # if np.any(phi >= 1.0):
    #     phi = phi / 100.0

    phi = _normalize_porosity(phi, porosity_units)

    k_d = k_s * ((1.0 - phi) / (1.0 + cs * phi))
    g_d = g_s * ((1.0 - phi) / (1.0 + 1.5 * cs * phi))

    return k_d, g_d


def voigt_berie(k_l, rho_l, k_g, rho_g, s_g):
    """Power-law fluid bulk modulus with linear liquid/gas density mixing."""
    k_f = (k_l - k_g) * ((1 - s_g) ** 5) + k_g
    rho_f = rho_l * (1 - s_g) + rho_g * s_g
    return k_f, rho_f


def biot_gassmann(phi, k_f, k_s, k_d, porosity_units="auto"):
    """Biot-Gassmann equation for saturated bulk modulus."""
    # if np.any(phi >= 1): phi = phi / 100.0

    phi = _normalize_porosity(phi, porosity_units)

    k_f, k_s, k_d, phi = np.broadcast_arrays(k_f, k_s, k_d, phi)
    if (
        not all(np.isfinite(v).all() for v in (k_f, k_s, k_d))
        or np.any(k_f <= 0)
        or np.any(k_s <= 0)
        or np.any(k_d < 0)
        or np.any(k_d > k_s)
    ):
        raise ValueError("Require positive fluid/solid moduli and 0 <= Kd <= Ks.")
    alpha = 1 - k_d / k_s
    storage = phi / k_f + (alpha - phi) / k_s
    if np.any((storage <= 0) & (phi > 0)):
        raise ValueError("Gassmann parameters give non-positive storage compliance.")
    M = np.divide(
        1.0, storage, out=np.zeros_like(storage, dtype=float), where=storage > 0
    )
    C = alpha * M
    k_u = k_d + alpha * C
    # At zero porosity the solid has no pore-fluid coupling.
    return (
        np.where(phi == 0, k_s, k_u),
        np.where(phi == 0, 0.0, C),
        np.where(phi == 0, 0.0, M),
    )


def weighted_average(prop1, prop2, volume1):
    """Simple linear weighted average (Voigt)."""
    volume2 = 1 - volume1
    mixed = prop1 * volume1 + prop2 * volume2
    return mixed


def vrh(prop1, prop2, volume1, method="vrh"):
    """Voigt/Reuss/Hill bounds with explicit handling of zero-modulus phases."""
    a, b, fraction = np.broadcast_arrays(
        np.asarray(prop1, float), np.asarray(prop2, float), np.asarray(volume1, float)
    )
    if (
        not all(np.isfinite(v).all() for v in (a, b, fraction))
        or np.any(a < 0)
        or np.any(b < 0)
        or np.any((fraction < 0) | (fraction > 1))
    ):
        raise ValueError("Moduli must be non-negative and phase fractions in [0, 1].")
    voigt = fraction * a + (1 - fraction) * b
    compliance = np.divide(fraction, a, out=np.zeros_like(a), where=a > 0)
    compliance += np.divide(1 - fraction, b, out=np.zeros_like(b), where=b > 0)
    zero_phase = ((a == 0) & (fraction > 0)) | ((b == 0) & (fraction < 1))
    reuss = np.divide(
        1.0, compliance, out=np.zeros_like(a), where=(compliance > 0) & ~zero_phase
    )
    if method.lower() == "voigt":
        return voigt
    if method.lower() == "reuss":
        return reuss
    if method.lower() in ("vrh", "hill"):
        return 0.5 * (voigt + reuss)
    raise ValueError("Averaging method must be voigt, reuss, or vrh.")


# -----------------------------------------------------------------------------
# Parameter Conversion Utilities
# -----------------------------------------------------------------------------


def kmd2vd(k, mu, rho):
    """Moduli -> Velocities"""
    vp = np.sqrt((k + 4.0 / 3.0 * mu) / rho)
    vs = np.sqrt(mu / rho)
    rho = rho
    return vp, vs, rho


def vd2kmd(vp, vs, rho):
    """
    Velocities -> bulk modulus K, shear modulus mu, density
    """
    k = rho * (vp**2 - (4.0 / 3.0) * vs**2)
    mu = rho * vs**2
    return k, mu, rho


def lmd2vd(lam, mu, rho):
    """Lame modulus -> Velocities"""
    vp = np.sqrt((lam + 2 * mu) / rho)
    vs = np.sqrt(mu / rho)
    rho = rho
    return vp, vs, rho


def vd2lmd(vp, vs, rho):
    """Velocities -> Lame modulus"""
    lam = rho * (vp**2 - 2 * vs**2)
    mu = rho * vs**2
    rho = rho
    return lam, mu, rho


def _pcs_fractions(pcs_model):
    """PCS fields are fractions; porosity may explicitly declare percent units."""
    phi = _normalize_porosity(
        pcs_model["phi"], pcs_model.get("porosity_units", "fraction")
    )
    phi, clay, water = np.broadcast_arrays(
        phi, np.asarray(pcs_model["cc"], float), np.asarray(pcs_model["sw"], float)
    )
    if any(
        not np.isfinite(v).all() or np.any((v < 0) | (v > 1)) for v in (clay, water)
    ):
        raise ValueError(
            "Clay content and water saturation must be finite fractions in [0, 1]."
        )
    return phi, clay, water


def pcs2dv_vrh(pcs_model, rock_properties):
    """Porosity/Clay/Sat -> Vp/Vs/Rho using VRH mixing."""
    phi, cc, sw = _pcs_fractions(pcs_model)

    # Unpack properties
    k_q = rock_properties["k_q"]
    k_c = rock_properties["k_c"]
    k_w = rock_properties["k_w"]
    k_h = rock_properties["k_h"]

    mu_q = rock_properties["mu_q"]
    mu_c = rock_properties["mu_c"]

    rho_q = rock_properties["rho_q"]
    rho_c = rock_properties["rho_c"]
    rho_w = rock_properties["rho_w"]
    rho_h = rock_properties["rho_h"]

    # Bulk Modulus (Voigt-Reuss average)
    kv = (1 - phi) * (k_c * cc + k_q * (1 - cc)) + phi * (k_w * sw + k_h * (1 - sw))

    # Reuss inverse sum
    term_solid = cc / k_c + (1 - cc) / k_q
    term_fluid = sw / k_w + (1 - sw) / k_h
    kr = 1.0 / ((1 - phi) * term_solid + phi * term_fluid)

    k = 0.5 * (kv + kr)

    # Shear Modulus
    muv = (1 - phi) * (mu_c * cc + mu_q * (1 - cc))

    # Reuss average for suspension (fluid has mu=0) is 0
    mur = np.where(np.asarray(phi) == 0, vrh(mu_c, mu_q, cc, method="reuss"), 0.0)
    mu = 0.5 * (muv + mur)

    # Density
    rho_f = weighted_average(rho_w, rho_h, sw)
    rho_s = weighted_average(rho_c, rho_q, cc)
    rho = weighted_average(rho_f, rho_s, phi)

    # Velocities
    vp = np.sqrt((k + 4.0 / 3.0 * mu) / rho)
    vs = np.sqrt(mu / rho)

    dv_model = {
        "vp": np.asarray(vp, dtype=np.float32),
        "vs": np.asarray(vs, dtype=np.float32),
        "rho": np.asarray(rho, dtype=np.float32),
    }

    return dv_model


def pcs2dv_gassmann(pcs_model, rock_properties, method, fluid_method="voigt"):
    """Porosity/Clay/Sat -> Vp/Vs/Rho using Gassmann's relations.

    ``fluid_method`` controls effective fluid bulk-modulus mixing:
    ``"voigt"`` (default, patchy saturation, preserved for PyFWI compatibility)
    or ``"reuss"`` (Wood's law for uniform fluid mixing).
    """
    phi, cc, sw = _pcs_fractions(pcs_model)

    k_q = rock_properties["k_q"]
    k_c = rock_properties["k_c"]
    k_w = rock_properties["k_w"]
    k_h = rock_properties["k_h"]

    mu_q = rock_properties["mu_q"]
    mu_c = rock_properties["mu_c"]

    rho_q = rock_properties["rho_q"]
    rho_c = rock_properties["rho_c"]
    rho_w = rock_properties["rho_w"]
    rho_h = rock_properties["rho_h"]
    cs = rock_properties["cs"]

    # Fluid properties
    rho_f = weighted_average(rho_w, rho_h, sw)
    k_f = vrh(k_w, k_h, sw, method=fluid_method)

    # Solid properties (Frame)
    k_s = vrh(k_c, k_q, cc, method)
    mu_s = vrh(mu_c, mu_q, cc, method)
    rho_s = weighted_average(rho_c, rho_q, cc)

    # Drained Moduli
    k_d, mu_d = drained_moduli(phi, k_s, mu_s, cs)

    # Saturated (Un-drained) Moduli via Gassmann
    k_u, _, _ = biot_gassmann(phi, k_f, k_s, k_d)

    # Effective Density
    rho = weighted_average(rho_f, rho_s, phi)

    # Velocities
    vp = np.sqrt((k_u + 4.0 / 3.0 * mu_d) / rho)
    vs = np.sqrt(mu_d / rho)

    dv_model = {
        "vp": np.asarray(vp, dtype=np.float32),
        "vs": np.asarray(vs, dtype=np.float32),
        "rho": np.asarray(rho, dtype=np.float32),
    }

    return dv_model


def pcs2dv_han(pcs_model, rock_properties):
    """Porosity/Clay/Sat -> Vp/Vs/Rho using Han's relations.

    Han returns velocities in km/s in its standard empirical form.
    This function converts them to m/s for seismic modeling.
    """
    phi, cc, sw = _pcs_fractions(pcs_model)

    rho_q = rock_properties["rho_q"]
    rho_c = rock_properties["rho_c"]
    rho_w = rock_properties["rho_w"]
    rho_h = rock_properties["rho_h"]

    # Properties of the effective fluid
    rho_f = weighted_average(rho_w, rho_h, sw)
    rho_s = weighted_average(rho_c, rho_q, cc)
    rho = weighted_average(rho_f, rho_s, phi)

    # The calibrated Han relation uses km/s; modeling uses m/s.
    vp, vs = Han(phi, cc)  # km/s
    vp = 1000.0 * vp  # m/s
    vs = 1000.0 * vs  # m/s

    dv_model = {
        "vp": np.asarray(vp, dtype=np.float32),
        "vs": np.asarray(vs, dtype=np.float32),
        "rho": np.asarray(rho, dtype=np.float32),
    }

    return dv_model


# -----------------------------------------------------------------------------
# Execution Block
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Build the demonstration model directly from NumPy arrays.
    model = {"vp": np.full((100, 100), 2500.0, dtype=np.float32)}
    model["vp"][:50] = 2400.0

    model["rho"] = Density().gardner(model["vp"], "metric")
    model["vs"] = ShearVelocity().poisson_ratio_vs(model["vp"], 0.25)

    vp1, vs1 = Han(phi=0.55, cc=0.25)

    vp1 = np.array([[vp1]])  # Make it 2D to match expected matrix shape for solver
    vs1 = np.array([[vs1]])

    print("Forward Han -> VP: {}, VS: {}".format(vp1[0, 0], vs1[0, 0]))

    # Reverse Han Check
    phi1, cc1 = reverse_Han(vp1, vs1)
    print("Reverse Han -> phi: {:.2f}, cc: {:.2f}".format(phi1[0, 0], cc1[0, 0]))
