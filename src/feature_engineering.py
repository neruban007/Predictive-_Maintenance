import numpy as np
import pandas as pd

def engineer_features(df_input):
    """
    Applies physics-informed feature engineering based on mechanical & thermodynamic principles:
    1. Temp_Diff (ΔT = Process_Temp - Air_Temp) [K]
    2. Mechanical_Power (P_mech = Torque * Speed * 2 * pi / 60) [Watts]
    3. Overstrain_Index (S_strain = Torque * Tool_wear) [min * Nm]
    4. Thermal_Ratio (R_thermal = Process_Temp / Air_Temp)
    5. Type encoding (L=0, M=1, H=2)
    """
    df = df_input.copy()
    
    # Rename columns to standardized clean names if needed
    rename_dict = {
        'Air temperature': 'Air_temperature_K',
        'Air temperature [K]': 'Air_temperature_K',
        'Process temperature': 'Process_temperature_K',
        'Process temperature [K]': 'Process_temperature_K',
        'Rotational speed': 'Rotational_speed_rpm',
        'Rotational speed [rpm]': 'Rotational_speed_rpm',
        'Torque': 'Torque_Nm',
        'Torque [Nm]': 'Torque_Nm',
        'Tool wear': 'Tool_wear_min',
        'Tool wear [min]': 'Tool_wear_min',
        'Machine failure': 'Machine_failure'
    }
    df.rename(columns={k: v for k, v in rename_dict.items() if k in df.columns}, inplace=True)
    
    # Encode Type ordinally: L=0, M=1, H=2
    type_map = {'L': 0, 'M': 1, 'H': 2}
    if 'Type' in df.columns:
        df['Type_encoded'] = df['Type'].map(type_map).fillna(0).astype(int)
    
    # 1. Temperature Difference
    df['Temp_Diff_K'] = df['Process_temperature_K'] - df['Air_temperature_K']
    
    # 2. Mechanical Power (Watts)
    # Power = Torque (Nm) * Angular velocity (rad/s) = Torque * (rpm * 2 * pi / 60)
    df['Mechanical_Power_W'] = df['Torque_Nm'] * (df['Rotational_speed_rpm'] * (2.0 * np.pi / 60.0))
    
    # 3. Cumulative Overstrain Index (min * Nm)
    df['Overstrain_Index'] = df['Torque_Nm'] * df['Tool_wear_min']
    
    # 4. Thermal Ratio
    df['Thermal_Ratio'] = df['Process_temperature_K'] / df['Air_temperature_K']
    
    # Construct multi-class target: 0=No Failure, 1=HDF, 2=PWF, 3=OSF, 4=TWF, 5=RNF
    if all(col in df.columns for col in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']):
        def assign_multiclass(row):
            if row['Machine_failure'] == 0 and sum([row['HDF'], row['PWF'], row['OSF'], row['TWF'], row['RNF']]) == 0:
                return 0 # No failure
            # Assign primary failure mode
            if row['HDF'] == 1:
                return 1 # Heat Dissipation Failure
            elif row['PWF'] == 1:
                return 2 # Power Failure
            elif row['OSF'] == 1:
                return 3 # Overstrain Failure
            elif row['TWF'] == 1:
                return 4 # Tool Wear Failure
            elif row['RNF'] == 1:
                return 5 # Random Failure
            elif row['Machine_failure'] == 1:
                return 1 # Default failure mode if unclassified
            return 0
        df['MultiClass_Target'] = df.apply(assign_multiclass, axis=1)

    return df

def get_feature_sets():
    """
    Returns feature names for raw and full sets
    """
    raw_features = [
        'Type_encoded',
        'Air_temperature_K',
        'Process_temperature_K',
        'Rotational_speed_rpm',
        'Torque_Nm',
        'Tool_wear_min'
    ]
    
    engineered_features = [
        'Temp_Diff_K',
        'Mechanical_Power_W',
        'Overstrain_Index',
        'Thermal_Ratio'
    ]
    
    full_features = raw_features + engineered_features
    return raw_features, engineered_features, full_features

if __name__ == "__main__":
    from data_loader import load_ai4i_dataset
    raw_df = load_ai4i_dataset()
    df_feat = engineer_features(raw_df)
    raw_f, eng_f, full_f = get_feature_sets()
    print("Full Feature Set (10 features):", full_f)
    print(df_feat[full_f].describe().T[['mean', 'std', 'min', 'max']])
    if 'MultiClass_Target' in df_feat.columns:
        print("\nMultiClass Target Distribution:")
        print(df_feat['MultiClass_Target'].value_counts().sort_index())
