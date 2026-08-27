import pysynthesizeAndMFCC2 as pysy
import numpy as np

def scale_parameters_to_01_V1(parameters, direction=0):

    par_limits=np.array([[175, 305],
                [460, 560],
                [324, 415],
                [430, 540],
                [0,   2],
                [0,  40],
                [0,  15],
                [130, 206],
                [0,1]])

    par_range=par_limits[:,1]-par_limits[:,0]

    if direction==0:
        new_parameters=parameters-par_limits[:,0]
        new_parameters=new_parameters/par_range
    else:
        new_parameters=parameters*par_range
        new_parameters=new_parameters+par_limits[:,0]

    return new_parameters

def resetTube(F0):

    tubeStatus = pysy.TubeStatus(
    refl_coefs=np.zeros(15),
    zt=np.zeros(16),
    z0=np.zeros(16),
    zg=np.zeros(5),
    zl=np.zeros(5),
    nzl=np.zeros(2),
    nzt=np.zeros(11),
    nz0=np.zeros(11),
    z0_lips=0,
    nz0_lips=0,
    lastOutputSample=0,
    last_n_OutputSample=0,
    reflection_back_after_frac_delay_prev=0,  # reflection_back_after_frac_delay_prev=0,
    )

    exiStatus = pysy.ExiStatus(
    pitch=F0,
    phase=0,
    Tp_prev=0,
    Tn_prev=0,
    )

    pitchStatus = pysy.PitchStatus(
    prevPitch=[F0, F0],
    acceleration_time_left=0,
    kiihtyvyys=0,
    start_pitch=F0,
    target_pitch=F0,
    current_pitch=F0,
    )

    return tubeStatus, exiStatus, pitchStatus

def get_status_vector(tubeStatus, exiStatus, pitchStatus):
    # Convert all fields to NumPy arrays and concatenate them into a single vector
    tube_vector = np.concatenate([
        np.array(tubeStatus.refl_coefs),  # Ensure it's a NumPy array
        np.array(tubeStatus.zt),
        np.array(tubeStatus.z0),
        np.array(tubeStatus.zg),
        np.array(tubeStatus.zl),
        np.array(tubeStatus.nzl),
        np.array(tubeStatus.nzt),
        np.array(tubeStatus.nz0),
        np.array([tubeStatus.z0_lips]),
        np.array([tubeStatus.nz0_lips]),
        np.array([tubeStatus.lastOutputSample]),
        np.array([tubeStatus.last_n_OutputSample]),
        np.array([tubeStatus.reflection_back_after_frac_delay_prev])
    ])

    exi_vector = np.array([
        exiStatus.pitch,
        exiStatus.phase,
        exiStatus.Tp_prev,
        exiStatus.Tn_prev
    ])

    pitch_vector = np.array([
        *pitchStatus.prevPitch,
        pitchStatus.acceleration_time_left,
        pitchStatus.kiihtyvyys,
        pitchStatus.start_pitch,
        pitchStatus.target_pitch,
        pitchStatus.current_pitch
    ])

    # Concatenate all vectors into a single vector
    status_vector = np.concatenate([tube_vector, exi_vector, pitch_vector])
    return status_vector

def print_all(tubeStatus, exiStatus, pitchStatus):

    print(tubeStatus.refl_coefs)
    print(tubeStatus.zt)
    print(tubeStatus.z0)
    print(tubeStatus.zg)
    print(tubeStatus.zl)
    print(tubeStatus.nzl)
    print(tubeStatus.nzt)
    print(tubeStatus.nz0)
    print(tubeStatus.z0_lips)
    print(tubeStatus.nz0_lips)
    print(tubeStatus.lastOutputSample)
    print(tubeStatus.last_n_OutputSample)
    print(tubeStatus.c_reflection_back_after_frac_de)

    print(exiStatus.pitch)
    print(exiStatus.phase)
    print(exiStatus.Tp_prev)
    print(exiStatus.Tn_prev)
    
    print(pitchStatus.prevPitch)
    print(pitchStatus.acceleration_time_left)
    print(pitchStatus.kiihtyvyys)
    print(pitchStatus.start_pitch)
    print(pitchStatus.target_pitch)
    print(pitchStatus.current_pitch)
