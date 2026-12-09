# Physics-Informed Feature Engineering Definitions & Mathematical Specification

This document defines the physics-informed mathematical formulations, thermodynamic derivations, kinematic equations, and physical justifications for the engineered feature set used in our predictive maintenance framework.

---

## 1. Feature Formulations and Physical Interpretations

### 1. Temperature Difference ($\Delta T$)
- **Mathematical Formula:**
  $$\Delta T = T_{\text{process}} - T_{\text{air}}$$
- **Source Columns:** `Process temperature [K]`, `Air temperature [K]`
- **Physical Unit:** Kelvin ($K$)
- **Physical Interpretation:** Represents the temperature gradient between the active cutting tool interface and the ambient environment. In nominal milling operations, convective heat transfer ensures $\Delta T \ge 8.6\text{ K}$. When cooling jackets fail or heat accumulates due to inadequate lubrication, $\Delta T$ drops below $8.6\text{ K}$ while rotational speed is low ($\omega < 1,380\text{ RPM}$), triggering Heat Dissipation Failure (HDF).

---

### 2. Spindle Mechanical Power ($P_{\text{mech}}$)
- **Mathematical Formula:**
  $$P_{\text{mech}} = \tau \cdot \omega = \text{Torque [Nm]} \times \left(\text{Rotational speed [rpm]} \times \frac{2\pi}{60}\right)$$
- **Source Columns:** `Torque [Nm]`, `Rotational speed [rpm]`
- **Physical Unit:** Watts ($W$)
- **Physical Interpretation:** Represents the total electrical-to-mechanical rotary power transmitted by the spindle motor. The AI4I physical generator dictates that continuous spindle power must operate between $3,500\text{ W}$ and $9,000\text{ W}$. Power draws below $3,500\text{ W}$ indicate motor stalling or phase loss, while draws exceeding $9,000\text{ W}$ indicate catastrophic friction overload, causing Power Failure (PWF).

---

### 3. Cumulative Overstrain Index ($S_{\text{strain}}$)
- **Mathematical Formula:**
  $$S_{\text{strain}} = \tau \cdot w = \text{Torque [Nm]} \times \text{Tool wear [min]}$$
- **Source Columns:** `Torque [Nm]`, `Tool wear [min]`
- **Physical Unit:** $\text{min}\cdot\text{Nm}$
- **Physical Interpretation:** Captures the product of cutting force load ($\tau$) and cumulative plastic tool degradation ($w$). As cutting edges dull, tool-workpiece friction increases, multiplying mechanical stresses. When $S_{\text{strain}}$ exceeds critical metallurgical shear thresholds ($11,000\text{ min}\cdot\text{Nm}$ for Type L, $12,000$ for Type M, $13,000$ for Type H), tool catastrophic Overstrain Failure (OSF) occurs.

---

### 4. Thermal Dissipation Ratio ($R_{\text{thermal}}$)
- **Mathematical Formula:**
  $$R_{\text{thermal}} = \frac{T_{\text{process}}}{T_{\text{air}}}$$
- **Source Columns:** `Process temperature [K]`, `Air temperature [K]`
- **Physical Unit:** Dimensionless ratio
- **Physical Interpretation:** Normalized thermodynamic ratio measuring the relative expansion of thermal energy in the workpiece cutting zone relative to ambient baseline temperature.

---

## 2. Complete 10-Dimensional Feature Matrix ($S_{\text{full}}$)

| Feature Index | Feature Name | Domain Type | Source Sensors | Range (Min - Max) | Unit |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | `Type_encoded` | Categorical Quality | `Type` | 0, 1, 2 | Dimensionless |
| **2** | `Air_temperature_K` | Raw Sensor | Ambient Temp | 295.3 - 304.5 | Kelvin ($K$) |
| **3** | `Process_temperature_K` | Raw Sensor | Process Temp | 305.7 - 313.8 | Kelvin ($K$) |
| **4** | `Rotational_speed_rpm` | Raw Sensor | Spindle Encoder | 1,168 - 2,886 | RPM |
| **5** | `Torque_Nm` | Raw Sensor | Spindle Dynamometer | 3.8 - 76.6 | Newton-meters ($Nm$) |
| **6** | `Tool_wear_min` | Raw Sensor | Operating Timer | 0 - 253 | Minutes ($min$) |
| **7** | `Temp_Diff_K` | Physics-Engineered | $T_{\text{process}} - T_{\text{air}}$ | 7.6 - 12.1 | Kelvin ($K$) |
| **8** | `Mechanical_Power_W` | Physics-Engineered | $\tau \cdot \omega$ | 1,178.6 - 12,564.3 | Watts ($W$) |
| **9** | `Overstrain_Index` | Physics-Engineered | $\tau \cdot w$ | 0.0 - 18,348.8 | $\text{min}\cdot\text{Nm}$ |
| **10** | `Thermal_Ratio` | Physics-Engineered | $T_{\text{process}} / T_{\text{air}}$ | 1.025 - 1.041 | Dimensionless |
