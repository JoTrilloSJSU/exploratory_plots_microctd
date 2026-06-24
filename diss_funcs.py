import numpy as np
import pandas as pd
import datetime
import xarray as xr
import gsw

def cdnlp(sp, z):
    """
    Computes the neutral drag coefficient and 10 m wind speed using the
    iterative Large and Pond (1981) method.

    Parameters:
    -----------
    sp : float or array_like
        Wind speed at height z [m/s]
    z : float
        Measurement height [m]

    Returns:
    --------
    cd : float or array_like
        Neutral drag coefficient at 10 m
    u10 : float or array_like
        Wind speed adjusted to 10 m [m/s]
    """

    # Constants
    kappa = 0.4                  # von Karman constant
    a = np.log(z / 10.0) / kappa
    tol = 0.001                  # Convergence tolerance

    sp = np.asarray(sp)         # Ensure array for vectorization
    u10_old = np.zeros_like(sp)
    cd = np.full_like(sp, 1.15e-3)
    u10 = sp / (1 + a * np.sqrt(cd))

    # Iterative convergence
    iterating = np.abs(u10 - u10_old) > tol
    while np.any(iterating):
        u10_old = u10.copy()

        # Update cd based on u10 from last step
        cd = 4.9e-4 + 6.5e-5 * u10_old
        cd[u10_old < 10.15385] = 1.15e-3

        # Update u10
        u10 = sp / (1 + a * np.sqrt(cd))

        # Check convergence
        iterating = np.abs(u10 - u10_old) > tol

    return cd, u10


def stresslp(sp, z, rhoa=1.22):
    """
    Computes neutral wind stress using Large and Pond (1981).
    
    Parameters:
    -----------
    sp : float or array_like
        Wind speed [m/s]
    z : float
        Measurement height [m]
    rhoa : float, optional
        Air density [kg/m^3]. Default is 1.22 kg/m^3.
        
    Returns:
    --------
    tau : float or array_like
        Wind stress [N/m^2]
    """
    cd, u10 = cdnlp(sp, z)
    tau = rhoa * cd * u10**2
    return tau



def compute_row_stack_winds(ds_diss, ds_match, ds_wind_ship):
    # Filter wind directions
    #dir_idx = (ds_wind_ship['WD'].values > 20) & (ds_wind_ship['WD'].values < 340)
    true_wind = ds_wind_ship['TW'].values
    ship_time = ds_wind_ship['time'].values
    ship_head = ds_wind_ship['GY'].values
    true_wind_dir = ds_wind_ship['TI'].values

    # Turning Periods
    ship_head_rad = np.deg2rad(ship_head)
    ship_head_unwrap = np.unwrap(ship_head_rad)
    
    time_seconds = (ship_time - ship_time[0]) / np.timedelta64(1, 's')
    
    # Derivatives
    turn_rate = np.gradient(ship_head_unwrap, time_seconds)
    #accel = np.gradient(ds_wind_ship['SP'].values, time_seconds)
    speed = ds_wind_ship['SP'].values
    
    # Thresholds 
    turn_threshold = np.deg2rad(1.5)
    accel_threshold = 0.04
    speed_threshold = 2

    # Indices
    turn_idx = np.where(np.abs(turn_rate) > turn_threshold)[0]
    #speed_idx = np.where(np.abs(accel) > accel_threshold)[0]
    speed_idx = np.where(np.abs(speed) < speed_threshold)[0]
    
    # Combine 
    maneuver_idx = np.union1d(turn_idx, speed_idx)

    # Replace turning windows with NaN
    true_wind_filtered = true_wind.copy()

    for i in maneuver_idx:
        start_i = max(i-1, 0)   # match your plotting window (i-1:i+2)
        end_i = min(i+2, len(true_wind))
        true_wind_filtered[start_i:end_i] = np.nan

    valid_mask = ~np.isnan(true_wind_filtered)
    true_wind_valid = true_wind_filtered[valid_mask]
    ship_time_valid = ship_time[valid_mask]
    wind_dir_valid = true_wind_dir[valid_mask]
    
    # Convert to datetime for matching
    rounded_ship_times = pd.to_datetime(ship_time_valid)
    ship_arr = np.asarray(rounded_ship_times)


    diss_times = pd.to_datetime(ds_diss['profile_start_time_best'].values)
    rounded_diss_times = diss_times
    rounded_ship_times = pd.to_datetime(ship_time_valid)
    diss_arr = np.asarray(rounded_diss_times)
    # Now compute closest indices safely
    diff = ship_arr[:, None] - diss_arr
    mask = diff <= np.timedelta64(0)
    safe_diff = np.where(mask, np.abs(diff), np.timedelta64(10**18, 'ns'))
    idx = safe_diff.argmin(axis=0)
    five_min_idx = idx - 20

    # # Time difference for the closest past time
    # closest_diff_values = safe_diff[idx, np.arange(safe_diff.shape[1])]
    
    # # Replace times where closest past is >1 minute with NaT
    # one_minute = np.timedelta64(90, 's')
    # closest_times = ship_arr[idx]
    # closest_times = np.where(closest_diff_values > one_minute, np.datetime64('NaT'), closest_times)
    # five_minutes = np.timedelta64(300, 's')
    # five_minute_times = ship_arr[idx]
    # five_minute_times = np.where(closest_diff_values > five_minutes, np.datetime64('NaT'), five_minute_times)
            
    matched_wind_values = true_wind_valid[idx]
    matched_dir_values = wind_dir_valid[idx]
    matched_ship_time = rounded_ship_times[idx]

    fivemin_mean_matched_wind_values = np.array([
    np.nanmean(true_wind_valid[start:end])
    if (start >= 0 and end > start)
    else np.nan
    for start, end in zip(five_min_idx, idx)
    ])


    mask = pd.isna(ds_diss['profile_start_time_best'].values)
    matched_wind_values = np.where(mask, np.nan, matched_wind_values)
    matched_dir_values = np.where(mask, np.nan, matched_dir_values)

    n_depths = ds_match['P_best'].shape[1]
    row_stack_winds = np.tile(matched_wind_values[:, None], (1, n_depths))
    row_stack_dir = np.tile(matched_dir_values[:, None], (1, n_depths))

    fivemin_row_stack_winds = np.tile(fivemin_mean_matched_wind_values[:, None], (1, n_depths))

    return row_stack_winds, matched_ship_time, row_stack_dir, fivemin_row_stack_winds





def compute_LOTW(row_stack_winds, ds_match):
    wind_stress = xr.apply_ufunc(stresslp,row_stack_winds,11)
    u_star = np.sqrt(wind_stress / ds_match['SIGMA_0_best'])
    karman = 0.41
    LOTW = (u_star**3 / (karman * ds_match['P_best']))
    return LOTW




def compute_L_O(row_stack_winds,ds_diss,ds_match):
    if 'stations' in ds_diss.dims:
        ds_diss = ds_diss.rename({'stations': 'station'})
    
    wind_stress = xr.apply_ufunc(stresslp,row_stack_winds,11)
    u_star = np.sqrt(wind_stress / ds_match['SIGMA_0_best'])
    karman = 0.41
    viscosity = 10**(-6)
    
    I = ds_diss['avg_diss_best']/(viscosity * ds_match['N_squared_best'])
    K_rho = 0.2*(ds_diss['avg_diss_best']/ds_match['N_squared_best'])
    #N_cubed = (np.sqrt(ds_match['N_squared_best']))**3
    N_cubed = (np.sqrt(np.maximum(ds_match['N_squared_best'], 0)))**3
    L_o = np.sqrt(ds_diss['avg_diss_best']/(N_cubed))
    L_o_diss = u_star**2 * (N_cubed/karman**2)**(1/3)

    return L_o, L_o_diss, K_rho, I





def thorpe_displacement(ds_raw, ds_diss, ds_match):

    
    displacement = np.full_like(ds_raw['T_fast'], np.nan, dtype=float)
    L_T = np.full_like( ds_diss['P_start_best'], np.nan, dtype=float)
    N_squared_patch= np.full_like( ds_diss['P_start_best'], np.nan, dtype=float)

    
    best_profiles = (ds_diss['station_best_profile'].values - 1).astype(int)
    best_profiles = np.where(best_profiles>3, 0, best_profiles)
    station_indices = np.arange(ds_raw['P_fast'].shape[1])

    temp_profiles = ds_raw['T_fast'].values[best_profiles, station_indices, :]
    lat = np.nanmean(ds_diss['profile_lat_best'].values)
    P_fast = ds_raw['P_fast'].values.copy()
    P_fast[P_fast > 1e5] = np.nan 
    depth_from_p = -gsw.z_from_p(P_fast, lat)
    depth_profiles = depth_from_p[best_profiles, station_indices, :]
    print("Pressure range:", np.nanmin(ds_raw['P_fast']), np.nanmax(ds_raw['P_fast']))
    print("Depth range:", np.nanmin(depth_profiles), np.nanmax(depth_profiles))
    #depth_profiles = ds_raw['P_fast'].values[best_profiles, station_indices, :]

    #thermal explansion coefficient calculation

    SA = ds_match['SA_best'].values # = size of ds_diss['P_start_best']
    t = ds_match['T_slow_best'].values # = size of ds_diss['P_start_best']
    p = ds_match['P_best'].values # = size of ds_diss['P_start_best']
    pt0 = gsw.pt0_from_t(SA, t, p)
    CT = gsw.CT_from_pt(SA, pt0)
    alpha_therm = gsw.alpha(SA, CT, p)
    g = 9.81
    
 
    
    # Mask NaNs for sorting
    temp_profiles = np.where((temp_profiles < 1000), temp_profiles, np.nan)
    temp_masked = xr.where(np.isnan(temp_profiles), -np.inf, temp_profiles)
    sort_indices = np.argsort(-temp_masked, axis=1)
    reordered_temp = np.take_along_axis(temp_profiles, sort_indices, axis=1)
             
    station_idx = np.arange(temp_profiles.shape[0])[:, None]
    depth_profiles = np.where(depth_profiles < 1000, depth_profiles, np.nan)
    reordered_depth = np.take_along_axis(depth_profiles, sort_indices, axis=1)
    displacement = depth_profiles - reordered_depth 

    start_idx = ds_diss['P_start_best']
    end_idx = ds_diss['P_end_best']

    
    
    for k in range(start_idx.shape[1]):
        valid_station = ~np.isnan(start_idx[:, k]) & ~np.isnan(end_idx[:, k])
        stations_valid = np.where(valid_station)[0]         
        
        # Vectorized Thorpe scale calculation per valid station
        for idx, station in enumerate(stations_valid):
            start_depth = start_idx.values[station, k]
            end_depth   = end_idx.values[station, k]
            #depth_valid = (~np.isnan(start_depth)) & (~np.isnan(end_depth)) & (start_depth > 5)
            #depth_profiles_valid = 
            valid_depths = ~np.isnan(depth_profiles[station, :])
        
            #print('start_depth: ', start_depth[depth_valid], 'end_depth: ', end_depth[depth_valid])
            start_idx_val = None
            end_idx_val = None

            if not np.isnan(start_depth):
                if start_depth>5:
   
                    start_idx_val = np.abs(depth_profiles[station, valid_depths] - start_depth).argmin() 
                    end_idx_val = np.abs(depth_profiles[station, valid_depths] - end_depth).argmin()
                
    
            # print('start_depth: ', start_depth, 'end_depth: ', end_depth)
            # print('start_idx: ',start_idx_val, 'end_idx: ', end_idx_val)
            # print('start_idx_depth: ',depth_profiles[station, start_idx_val], 'end_idx_depth: ', depth_profiles[station, end_idx_val])
                    displacement_valid = displacement[station, valid_depths] 
                    L_T[station, k] = np.sqrt(np.nanmean(displacement_valid[start_idx_val:end_idx_val] ** 2))
            
            if L_T[station,k] > 0:
                reordered_temp_valid = reordered_temp[station, valid_depths]
                temp_profiles_valid = temp_profiles[station, valid_depths]
                T_sorted = reordered_temp_valid[start_idx_val:end_idx_val]
                T_og = temp_profiles_valid[start_idx_val:end_idx_val]
               
                #print(alpha_patch)
    
    alpha = 0.95
    N_cubed = (np.sqrt(ds_match['N_squared_best']))**3
 
    #N_cubed = (np.sqrt(np.maximum(ds_match['N_squared_best'], 0)))**3
    #N_cubed_patch = (np.sqrt(np.maximum(N_squared_patch, 0)))**3
    L_T_diss = alpha**-2 *L_T**2 * N_cubed
 

    
                
    return displacement, L_T, L_T_diss, reordered_temp




def save_as_nc(ds_diss,ds_raw,ds_match,ds_wind_ship):
    row_stack_winds, matched_ship_time, row_stack_dir, fivemin_row_stack_winds = compute_row_stack_winds(ds_diss, ds_match, ds_wind_ship)
    LOTW = compute_LOTW(row_stack_winds, ds_match)
    L_o, L_o_diss, K_rho, I = compute_L_O(row_stack_winds, ds_diss,ds_match)
    displacement, L_T, L_T_diss, reordered_temp = thorpe_displacement(ds_raw, ds_diss, ds_match)

    
    ds_match = ds_match.assign_coords(raw_depth=np.arange(displacement.shape[1]))
    
    # NumPy arrays 
    ds_match = ds_match.assign(wind_speed=(('station', 'depth'), row_stack_winds), wind_dir=(('station', 'depth'), row_stack_dir), matched_ship_time=(('station'), matched_ship_time),
        displacement=(('station', 'raw_depth'), displacement), L_T=(('station', 'depth'), L_T), mean_wind_speed=(('station', 'depth'), fivemin_row_stack_winds))
        
    # DataArrays 
    ds_match = ds_match.assign(LOTW_diss=LOTW, L_o=L_o, L_o_diss=L_o_diss, K_rho=K_rho, I=I, L_T_diss=L_T_diss,)

    return ds_match
