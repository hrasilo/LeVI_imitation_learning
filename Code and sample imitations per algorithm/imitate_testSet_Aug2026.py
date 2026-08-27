import shutil

import tensorflow as tf
import os
import numpy as np
import random
import wave
import scipy.io as sio
from myconstants import *
from featureFunctions_percentiles_Aug2026 import get_features_HNR01
import loadWhitenData_percentiles_select
# import objsize
# import psutil
from config_15frame import featureDim, inputLenFrames, orig_posit, tau, episodes, DATADIV, firstWindow, TEST_INTERVAL

from LeVI_actor_critic_agent_Nov2025 import agent
EpisodeN=99999 #Imitate after this many episodes
CORPUS="Azure" # LeVI or Azure
CONTRASTIVE_LOSS=1
CONTRASTIVE_LOSS_WEIGHT=1
MFCC_EVAL_MIN_COEFF_N=0
INVERT_SELF=0
SELF_WEIGHT=1
MFCC_dims=slice(MFCC_EVAL_MIN_COEFF_N,13)
ONLY_BABBLE=0
# INVERT_SELF=1
lookBackN=0
inFramesN=1+lookBackN
PLOT=1
TD_LEARNING = 0
USE_REAL_SPEECH=1
# WHITEN_METHOD=0 # Use LeVI synthesized data to whiten MFCC features
# WHITEN_METHOD=1 # Use bart corpus data to whiten MFCC features
# WHITEN_METHOD=2 # Use synthesized data to whiten MFCC features
HYBRID=0

NPARAM=9
MOD='norm'
SQUEEZE_PLOTS=1
if PLOT:
    from matplotlib import pyplot as plt

    if SQUEEZE_PLOTS:
        bigFig, axes = plt.subplots(3, 3, figsize=(8, 8))
        title_string='testing'
        bigFig.suptitle(title_string)
        axes=axes.flatten()
        axes_dict={
            "lossAxes" : axes[0],
            "TDLossAxes" : axes[1],
            "parameterAxes" : axes[2],
            "actorLossAxes" : axes[3],
            "MFCCLossAxes" : axes[4],
            "parAxes" : axes[5],
            "exiAxes" : axes[6],
            "HNRAxes" : axes[7],
            "PCAAxes" : axes[8]
            # "MFCC_debug_axes" : axes[9]
        }
else:
    SQUEEZE_PLOTS=0
    bigFig=None
    axes_dict=None

for RUN_NUMBER in range(1,11):
# for RUN_NUMBER in range(1,11):

    print("RUN_NUMBER", RUN_NUMBER)

    initializer = tf.keras.initializers.GlorotUniform()
    # modelFolder='/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test/IS_runs/afterJournal_15forward_twoStep_pysy_trajFix_0_REAL1_WH2_HY0_norm_GA0.9_1/'
    modelFolder=f'/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test/IS_runs/LeVI_actor_critic_main_Aug2026_16000_SI_{INVERT_SELF}_onlyB_0_contrast_{CONTRASTIVE_LOSS}_MFCC_{MFCC_EVAL_MIN_COEFF_N}_CORPUS_{CORPUS}_SW_{SELF_WEIGHT}_TD_{TD_LEARNING}_Npar_9_GAMMA_0_EP_100000_TI_2500_LB_0_cLossW_{CONTRASTIVE_LOSS_WEIGHT}_runNum_{RUN_NUMBER}'
    ACTOR_MODEL_NAME='ACTOR_MFCC_15_FORWARD_2step_trajFix2.h5'
    # saved_critic_model_episode_49999.h5

    
    output_folder=modelFolder+'/Imitations_after_'+str(EpisodeN)

    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)

    os.makedirs(output_folder)

    import time
    import sys

    artParamN=NPARAM


    from tensorflow.keras import layers, models
    from tensorflow.keras import backend as K
    from tensorflow.keras.layers import Input, Flatten, Bidirectional, Concatenate, Embedding, Dense, Dropout, LSTM, concatenate, TimeDistributed, Conv1D, GRU, Lambda, BatchNormalization, RepeatVector, Reshape
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    import pickle

    import copy

    #from matplotlib.animation import FFMpegWriter
    from scipy.io.wavfile import write
    import pickle
    metadata = dict(title='Movie Test', artist='Matplotlib',
                    comment='Test')
    #writer = FFMpegWriter(fps=15, metadata=metadata)
    #np.random.seed(1)
    #tf.random.set_seed(1)
    #random.seed(1)
    saveFiles=1
    if len(sys.argv)>1:
        CLUSTER=1
    else:
        CLUSTER=0
    print(CLUSTER)
    # CLUSTER=0
    if CLUSTER:
        datadir = sys.argv[1]
        print(datadir)
        output_folder = sys.argv[2]
        print(output_folder)
        GAMMA = float(sys.argv[3])
        print(GAMMA)
        N_param = int(sys.argv[4])
        TD_LEARNING = int(sys.argv[5])
        USE_REAL_SPEECH = int(sys.argv[6])
        WHITEN_METHOD = int(sys.argv[7])
        HYBRID = int(sys.argv[8])
    else:
        import simpleaudio as sa
        import matplotlib
        #matplotlib.use('Qt4agg')
        # matplotlib.use("Qt5Agg")
        from matplotlib import pyplot as plt
        playSound = 1
        datadir = "/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test"
        # output_folder = "LSTM"
        GAMMA=0

    MFCCs=[]

    if CORPUS=="Azure":
        loaddata = sio.loadmat(('%s/Azure_corpus_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat'  % datadir),variable_names=['MFCCs','HNRs_scaled','annotations']) # already whitened
        HNRs=loaddata['HNRs_scaled']
        with open('CG_and_Azure_corpus_utterance_order.txt', 'rb') as f:
            ORDERS = pickle.load(f)

        ORDER=ORDERS[RUN_NUMBER-1]
        DATADIV=2000
        WHITEN_METHOD=2 # Use Azure data to whiten MFCC features
    elif CORPUS=="LeVI":
        loaddata = sio.loadmat(('%s/LeVI_synthesized_CVCVCV_corpus_Nov2025.mat' % datadir),variable_names=['MFCCs','HNRs','allParameters','annotations']) # This has not been whitened
        with open('LeVI_synthesized_CVCVCV_corpus_order.txt', 'rb') as f:
            ORDERS = pickle.load(f)

        ORDER=ORDERS[RUN_NUMBER-1]
        HNRs=loaddata['HNRs']
        DATADIV=600
        WHITEN_METHOD=0 # Use LeVI synthesized data to whiten MFCC features
    elif CORPUS=="CG":
        loaddata = sio.loadmat(('%s/all_CG_Y2_UK_male_1_utterances_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat' % datadir),variable_names=['MFCCs','HNRs_scaled','allParameters','annotations']) # This has not been whitened
        HNRs=loaddata['HNRs_scaled']
        with open('CG_and_Azure_corpus_utterance_order.txt', 'rb') as f:
            ORDERS = pickle.load(f)

        ORDER=ORDERS[RUN_NUMBER-1]

        WHITEN_METHOD=3 # Use LeVI synthesized data to whiten MFCC features
    # annodata=sio.loadmat(('/Users/hrasilo/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test/Caregiver_Y2_UK_annotations_empty_1617_deleted.mat'), variable_names=['annotation'])

    annotations=loaddata['annotations']

    ordered_annotations=annotations[0][ORDER]
    ordered_annotations_test=ordered_annotations[DATADIV:]

    

    MFCCs=loaddata['MFCCs']
    MFCCs=MFCCs[0]
    MFCCs=MFCCs[ORDER]

    HNRs=HNRs[0]
    HNRs=HNRs[ORDER]


    if not USE_REAL_SPEECH:
        artParameters=loaddata['allParameters']
        artParameters=artParameters[0]
        artParameters=artParameters[ORDER]
        artParameters_train=artParameters[0:DATADIV]
        artParameters_test=artParameters[DATADIV:]
    else:
        artParameters_test=[]
        artParameters_train=[]

    whitenData = loadWhitenData_percentiles_select.WhitenData(datadir,WHITEN_METHOD)

    MFCCs2=[]
    HNRs2=[]

    ENERGIES=[]
    #Whiten:
    for i in range(len(MFCCs)):
        if USE_REAL_SPEECH: #Just clip and change dimensions
            Energy=MFCCs[i][:,0]
            E_scaled=(Energy-min(Energy))/(max(Energy)-min(Energy))
            ENERGIES.append(np.squeeze(E_scaled))
            MFCCs2.append(MFCCs[i][:,MFCC_dims])
            HNRs2.append(np.squeeze(HNRs[i]))
        else: #Whiten as well
            Energy=MFCCs[i][:,0]
            ENERGIES.append((Energy-min(Energy))/(max(Energy)-min(Energy)))
            x=MFCCs[i][:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
            MFCCs2.append(x/whitenData.MFCC_SD[MFCC_dims])
            x=(HNRs[i]+10)/95
            HNRs2.append(np.squeeze(x))


    MFCCs=MFCCs2
    MFCCs2=[]

    MFCCs_train=MFCCs[0:DATADIV]
    MFCCs_test=MFCCs[DATADIV:]
    ENERGIES_train=ENERGIES[0:DATADIV]
    ENERGIES_test=ENERGIES[DATADIV:]

    # test_word_indices=range(0,1)
    test_word_indices=range(0,50)
    # test_word_indices=range(0,len(MFCCs_test))

    HNRs=HNRs2
    HNRs2=[]

    HNRs_train=HNRs[0:DATADIV]
    HNRs_test=HNRs[DATADIV:]



    artParameters=[]
    HNRs=[]
    MFCCs=[]


    global parFig, parAxes, exiFig, exiAxes, HNRFig, HNRAxes
    from LeVI_actor_critic_test_Nov2025 import test_imitation

    if not CLUSTER and not PLOT:
        lossFig, lossAxes = plt.subplots(1, 1)
        TDLossFig, TDLossAxes = plt.subplots(1, 1)
        parameterFig, parameterAxes = plt.subplots(1, 1)
        actorLossFig, actorLossAxes = plt.subplots(1, 1)

        MFCCLossFig, MFCCLossAxes = plt.subplots(1,1)
        MFCCLossFig2, MFCCLossAxes2 = plt.subplots(1,1)
        HNRLossFig2, HNRLossAxes2 = plt.subplots(1,1)


    agent1=agent(TD_LEARNING, GAMMA, MOD, evalFeatLen, whitenData, output_folder, artParamN, MFCC_dims, lookBackN, inFramesN, INVERT_SELF, SELF_WEIGHT, ONLY_BABBLE, CONTRASTIVE_LOSS, CONTRASTIVE_LOSS_WEIGHT, initF0=120)

    all_change_losses=[]
    all_rewards=[]

    all_Q_losses=[]
    all_critic_MFCC_losses=[]

    all_critic_HNR_losses=[]
    all_actor_losses=[]
    all_actor_HNR_losses=[]
    all_actor_MFCC_losses=[]
    total_global_reward=0
    total_actions_taken=0
    all_current_Q_values=[]
    all_actor_reco_losses=[]
    all_TD_losses=[]

    all_drawn_parameters=[]
    all_drawn_excitations=[]
    all_parameter_errors=[]
    all_parameter_errors_per_frame=[]

    HNR_all_out_vs_in_errors_test=[]
    HNR_all_critic_vs_in_errors_test=[]
    HNR_all_critic_vs_out_errors_test=[]
    all_MFCC_out_vs_in_errors=[]

    all_drawn_HNR_out=[]
    all_drawn_HNR_in=[]
    interval=100 #For testing
    episode_MFCC_errors=[]


    agent1.actor.model.load_weights(('%s/saved_actor_model_episode_%s.h5' % (modelFolder, EpisodeN)))
    agent1.critic.model.load_weights(('%s/saved_critic_model_episode_%s.h5' % (modelFolder, EpisodeN)))

    agent1.actor.model.save(ACTOR_MODEL_NAME)


    # Test all words
    print('Testing')

    (all_HNR_out_vs_in_errors_per_word,
        HNR_all_critic_vs_in_errors_test_per_word,
        HNR_all_critic_vs_out_errors_test_per_word,
        E_all_out_vs_in_errors_test_per_word, 
        all_MFCC_out_vs_in_errors_per_word,
        all_parameter_errors_per_word,
        _MFCC_error_per_frame,
        _HNR_error_per_frame) = test_imitation(agent1, MFCCs_test, HNRs_test, ENERGIES_test, test_word_indices, TD_LEARNING, whitenData, PLOT, output_folder, artParamN, SQUEEZE_PLOTS, bigFig, axes_dict, get_features_HNR01, initializer, MFCC_dims, CORPUS, lookBackN, inFramesN, artParameters_test=[], save_wavs=1, annotations=ordered_annotations_test)

