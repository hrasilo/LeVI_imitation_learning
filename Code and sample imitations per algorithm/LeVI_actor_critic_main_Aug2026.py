import tensorflow as tf
import os
import numpy as np
import random
import wave
import scipy.io as sio
from myconstants import *
from featureFunctions_percentiles_Aug2026 import get_features_HNR01, scale_HNR_using_percentiles
import loadWhitenData_percentiles_select
import shutil
from helpFunctions2 import scale_parameters_to_01_V1
# import objsize
# import psutil
from config_15frame_noLB import inputLenFrames, orig_posit, tau, N_param
import psutil
import argparse


parser = argparse.ArgumentParser(description="Process some parameters.")
parser.add_argument('--fs_synthesis', type=int, help="FS for synthesis for VT scaling", default=16000)
parser.add_argument('--init_F0', type=int, help="F0 for imitating agent", default=120)
parser.add_argument('--use_cluster', type=int, help="is cluster used or not", default=0)
parser.add_argument('--enable_self_inversion', type=int, help="Learning to invert own productions", default=1)
parser.add_argument('--datadir', type=str, help="Path to input data", default="/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test")
parser.add_argument('--output_folder', type=str, help="Output dir", default="/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test/IS_runs/")
parser.add_argument('--MFCC_EVAL_MIN_COEFF_N', type=int, help="lowest MFCC component in evaluation", default=0)
parser.add_argument('--art_parameters_N', type=int, help="how many articulatory parameters are optimized", default=9)
parser.add_argument('--GAMMA', type=float, help="temporal difference learning gamma value", default=0.9)
parser.add_argument('--self_weight', type=int, help="self_weight", default=1)
parser.add_argument('--episodes', type=int, help="N episodes run", default=50000)
parser.add_argument('--TD_learning', type=int, help="TD_learning on", default=0)
parser.add_argument('--corpus', type=str, help="Corpus used", default="LeVI")
parser.add_argument('--only_babble', type=int, help="Should the agent learn only based on own babbles (not imitation)", default=0)
parser.add_argument('--contrastive_loss', type=int, help="Use contrastive Loss InfoNCE", default=0)
parser.add_argument('--test_interval', type=int, help="When test set is tested", default=300)
parser.add_argument('--lookBack', type=int, help="N lookback blocks", default=0)
parser.add_argument('--contrastive_loss_weight', type=float, help="Weight for contrastive loss", default=0)
parser.add_argument('--runNum', type=int, help="Run number", default=0)
# TEST_INTERVAL=200

args = parser.parse_args()

title_string = (f"FS Synthesis: {args.fs_synthesis}, "
         f"Init F0: {args.init_F0}, "
         f"Use Cluster: {args.use_cluster}, "
         f"Invert self: {args.enable_self_inversion}, ")

lookBackN=args.lookBack
inFramesN=1+lookBackN
firstWindow=lookBackN # If lookBack == 1 for example, can only start from frame 1
TEST_INTERVAL=args.test_interval
SQUEEZE_PLOTS=1
SELF_WEIGHT=args.self_weight
CORPUS=args.corpus
N_EPISODES=args.episodes
GAMMA=args.GAMMA
FS_SYNT=args.fs_synthesis
INIT_F0=args.init_F0
MFCC_dims=slice(args.MFCC_EVAL_MIN_COEFF_N,13)

RUN_NUMBER=args.runNum-1
INVERT_SELF=args.enable_self_inversion
ONLY_BABBLE=args.only_babble
CONTRASTIVE_LOSS=args.contrastive_loss
CONTRASTIVE_LOSS_WEIGHT=args.contrastive_loss_weight
print("Synthesis FS is " + str(FS_SYNT))

print(f"Run number is {RUN_NUMBER})")

datadir=args.datadir
output_folder=args.output_folder
filename=os.path.basename(__file__)[:-3]+str(FS_SYNT)

artParamN=args.art_parameters_N
TD_LEARNING = args.TD_learning

PLOT=0
MOD='norm'

# episodes=30
DO_NOT_TEST=0 #For debugging / profiling
# def set_seeds(seed=SEED):
#     os.environ['PYTHONHASHSEED'] = str(seed)
#     random.seed(seed)
#     tf.random.set_seed(seed)
#     np.random.seed(seed)

# def set_global_determinism(seed=SEED):
#     set_seeds(seed=seed)
#     os.environ['TF_DETERMINISTIC_OPS'] = '1'
# Call the above function with seed value
#set_global_determinism(seed=SEED)


import time
import sys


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
    # GAMMA = float(sys.argv[3])
    # print(GAMMA)
    # artParamN = int(sys.argv[4])
    
    # TD_LEARNING = int(sys.argv[5])
    # USE_REAL_SPEECH = int(sys.argv[6])
    # WHITEN_METHOD = int(sys.argv[7])
    # HYBRID = int(sys.argv[8])
    # MOD = sys.argv[9]
    # print(MOD)
    # print(MOD=="norm")
    PLOT=0
else:
    
    import simpleaudio as sa
    import matplotlib
    #matplotlib.use('Qt4agg')
    matplotlib.use("Qt5Agg")
    from matplotlib import pyplot as plt
    playSound = 1
    datadir = "/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test"
    filename=os.path.basename(__file__)[:-3]
    output_folder = "/Users/heikki/Documents/PostDoc/Matlab/LeVI/DQN_tests/Evolang2022_test/IS_runs/"+filename
    if not os.path.exists(output_folder):
      os.makedirs(output_folder)
      print("Directory created successfully!")
    else:
      print("Directory already exists!")
      
    GAMMA=0.9

from LeVI_actor_critic_agent_Aug2026 import agent

if MOD=="bidi_longer" or MOD=="norm_longer":
    evalFeatLen=18
else:
    evalFeatLen=15



MFCCs=[]
if CORPUS=="Azure":
    loaddata = sio.loadmat(('%s/Azure_corpus_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat'  % datadir),variable_names=['MFCCs','HNRs_scaled']) # already whitened
    HNRs=loaddata['HNRs_scaled']
    with open('CG_and_Azure_corpus_utterance_order.txt', 'rb') as f:
        ORDERS = pickle.load(f)

    ORDER=ORDERS[RUN_NUMBER]
    DATADIV=2000
    WHITEN_METHOD=2 # Use Azure data to whiten MFCC features
elif CORPUS=="LeVI":
    loaddata = sio.loadmat(('%s/LeVI_synthesized_CVCVCV_corpus_Nov2025.mat' % datadir),variable_names=['MFCCs','HNRs','allParameters']) # This has not been whitened
    with open('LeVI_synthesized_CVCVCV_corpus_order.txt', 'rb') as f:
        ORDERS = pickle.load(f)

    ORDER=ORDERS[RUN_NUMBER]
    HNRs=loaddata['HNRs']
    DATADIV=600
    WHITEN_METHOD=0 # Use LeVI synthesized data to whiten MFCC features
elif CORPUS=="CG":
    loaddata = sio.loadmat(('%s/all_CG_Y2_UK_male_1_utterances_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat' % datadir),variable_names=['MFCCs','HNRs_scaled','allParameters']) # This has not been whitened
    HNRs=loaddata['HNRs_scaled']
    with open('CG_and_Azure_corpus_utterance_order.txt', 'rb') as f:
        ORDERS = pickle.load(f)

    ORDER=ORDERS[RUN_NUMBER]
    DATADIV=2000
    WHITEN_METHOD=3 # Use LeVI synthesized data to whiten MFCC features

MFCCs=loaddata['MFCCs']
MFCCs=MFCCs[0]
MFCCs=MFCCs[ORDER]


HNRs=HNRs[0]
HNRs=HNRs[ORDER]

if CORPUS=="LeVI":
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
    if CORPUS=="Azure" or CORPUS=="CG": #Just clip and change dimensions
        Energy=MFCCs[i][:,0]
        E_scaled=(Energy-min(Energy))/(max(Energy)-min(Energy))
        ENERGIES.append(np.squeeze(E_scaled))
        MFCCs2.append(MFCCs[i][:,MFCC_dims])
        HNRs2.append(np.squeeze(HNRs[i]))
    elif CORPUS=="LeVI": #Whiten and scale HNR as well
        Energy=MFCCs[i][:,0]
        ENERGIES.append((Energy-min(Energy))/(max(Energy)-min(Energy)))
        x=MFCCs[i][:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
        MFCCs2.append(x/whitenData.MFCC_SD[MFCC_dims])
        x=scale_HNR_using_percentiles(HNRs[i], whitenData)
        HNRs2.append(np.squeeze(x))


MFCCs=MFCCs2
MFCCs2=[]



MFCCs_train=MFCCs[0:DATADIV]
MFCCs_test=MFCCs[DATADIV:]
ENERGIES_train=ENERGIES[0:DATADIV]
ENERGIES_test=ENERGIES[DATADIV:]

# test_word_indices=range(0,10)
test_word_indices=range(0,len(MFCCs_test))

HNRs=HNRs2
HNRs2=[]

HNRs_train=HNRs[0:DATADIV]
HNRs_test=HNRs[DATADIV:]


artParameters=[]
HNRs=[]
MFCCs=[]

UP=[]
for pp in range(0,artParamN):
    UP.append(pp)  #Used parameters

print("Training parameters:")
print(UP)
print("Time difference learning is: %s" % TD_LEARNING)


global parFig, parAxes, exiFig, exiAxes, HNRFig, HNRAxes
from LeVI_actor_critic_test_Nov2025 import test_imitation

# memFig, memAxes = plt.subplots(1, 1)
if PLOT:
    if SQUEEZE_PLOTS:
        bigFig, axes = plt.subplots(3, 3, figsize=(8, 8))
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
        bigFig=[]
        lossFig, lossAxes = plt.subplots(1, 1)
        TDLossFig, TDLossAxes = plt.subplots(1, 1)
        parameterFig, parameterAxes = plt.subplots(1, 1)
        actorLossFig, actorLossAxes = plt.subplots(1, 1)

    criticLossFig, MFCCLossAxes = plt.subplots(1,1)
else:
    bigFig=[]
    axes_dict=[]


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

all_HNR_out_vs_in_errors=[]
HNR_all_critic_vs_in_errors_test=[]
HNR_all_critic_vs_out_errors_test=[]
all_MFCC_out_vs_in_errors=[]

all_drawn_HNR_out=[]
all_drawn_HNR_in=[]

all_mems_used=[]

all_grad_stats=[]
all_actor_grad_stats=[]
all_critic_grad_stats=[]
all_actor_grads=[]
episode_MFCC_errors=[]

all_round2_MFCC_losses = []
all_round2_HNR_losses = []
all_action_match_losses = []
all_HNR_match_losses = []

initializer = tf.keras.initializers.GlorotUniform()

start_train = time.process_time()



for e in range(N_EPISODES):
    mem_used=psutil.Process(os.getpid()).memory_info().rss / 1024**2
    if (e % 100) == 0:
        print(f"Memory usage (MB): {mem_used:.2f}")
    # all_mems_used=np.append(all_mems_used, mem_used)
    # memAxes.cla()
    # memAxes.plot(all_mems_used)
    # memFig.canvas.draw()
    # memFig.canvas.flush_events()
    
    targetPosit=np.zeros((9,5))
    targetTime=np.zeros((9,5))

    agent1.reset()

    total_reward=0
    rewards=[]
    states=[]
    #all_rewards=[]
    actions=[]
    taken_actions=[]
    start=0
    change_losses=[]

    actor_losses=[]
    actor_HNR_losses=[]
    actor_MFCC_losses=[]
    current_Q_values=[]
    actor_reco_losses=[]
    
    round2_MFCC_losses = []
    round2_HNR_losses = []
    action_match_losses = []
    HNR_match_losses = []
    TD_losses=[]

    total_wav=[]
    total_HNR_out=[]
    total_MFCC_out=[]
    critic_HNR_out=[]
    total_HNR_in=[]
    all_parameters=[]
    total_MFCC=[]
    outMFCC=[]

    critic_MFCC_losses=[]
    critic_HNR_losses=[]
    Q_losses=[]
    critic_outs=[]
    all_pitches=[]

    all_synt_samples=[]
    all_buffer_indices=[]
    word=random.randint(0, len(MFCCs_train)-1)
    utterance_MFCCs=MFCCs_train[word]
    utterance_HNRs=HNRs_train[word]
    utterance_ENERGY=ENERGIES_train[word]
    lastWindow=int(np.floor(utterance_MFCCs.shape[0]/inputLenFrames))-inFramesN
    # print("last window is %s",lastWindow)
    
    if CORPUS=="LeVI":
        # Ground truth targets and their times
        trueParameters=artParameters_train[word]
        targets=trueParameters[14::15]
        targets=scale_parameters_to_01_V1(targets)
        times=np.ones([targets.shape[0],9])*5/20
        conc = np.empty([targets.shape[0], 18])
        conc[:,0::2] = targets
        conc[:,1::2] = times
        targets2tile=np.tile(conc,(2,1))

    if lastWindow>2:

        for i in range(firstWindow,lastWindow):
            
            if i==firstWindow:
                agent1.reset_states()

                agent1.sequence_start=1
                agent1.actor.model.reset_states()
                agent1.critic.model.reset_states()
            else:
                agent1.sequence_start=0

            if i==lastWindow-1:
                agent1.sequence_end=1
            else:
                agent1.sequence_end=0
            

            start=i*inputLenFrames
            total_actions_taken += 1


            MFCCin = utterance_MFCCs[start-inputLenFrames*lookBackN:start+inputLenFrames*(inFramesN-lookBackN),:]
            HNRin = utterance_HNRs[start-inputLenFrames*lookBackN:start+inputLenFrames*(inFramesN-lookBackN)]
            frameEnergy=np.mean(utterance_ENERGY[start:start+15])
            HNRin=HNRin[..., np.newaxis]
            # print(HNR)
            # print("HNR in is:")
            # print(HNRin)
            # print("Before choosing")
            # print(targetPosit)
            # print(targetTime)
            # start = time.process_time()
            
            action, excitation = agent1.choose_action(MFCCin, HNRin, e, use_noise=1)
            #addedTimesOut are 0-1
            # print("Choosing action, buffer counter is %s. Time passed %s" % (agent1.buffer_counter, time.process_time() - start))
            # print("Excitation is:")
            # print(excitation)
            #Add action to targetPosit and targetTime

            # print(excitation)
            # input()
            # excitation = np.ones([15])*2
            #action=targets[i,:]
            #action=action[np.newaxis,...]
            #print(action)
            if artParamN<9 and CORPUS=="LeVI":
                filledAction = np.reshape(targets2tile[i,:],(1,18))
                for par in range(0,artParamN):
                    filledAction[0,par*2]=action[0,par*2]
                    filledAction[0,par*2+1]=action[0,par*2+1]
            else:
                filledAction=action

            agent1.action=filledAction
            synt_samples, parameters, buf_index, pitchTrajectory = agent1.act(filledAction, excitation, fill_buffer=1)
            all_buffer_indices.append(buf_index)
            all_synt_samples.append(synt_samples)
            all_pitches.append(pitchTrajectory)


        # plt.plot(train_word_parameters)
        # plt.show()
        
        # total_critic_out += sum(critic_outs)
        # mean_critic_out=total_critic_out/total_actions_taken
        # print("mean critic_out {} ".format(mean_critic_out))

        all_synt_samples = np.concatenate(all_synt_samples, axis=1)
        all_synt_samples = all_synt_samples / np.max(np.abs(all_synt_samples))

        all_pitches=np.concatenate(all_pitches, axis=1)
        full_MFCC, full_HNR, Energy = get_features_HNR01(all_synt_samples, all_pitches, whitenData, MFCC_dims)
        full_HNR=full_HNR[..., np.newaxis]
        # total_MFCC_out=np.append(total_MFCC_out, full_MFCC, axis=0)
        # total_HNR_out=np.append(total_HNR_out, full_HNR, axis=0)
        #
        # all_HNR_out=np.squeeze(total_HNR_out)

        # episode_HNR_error = np.mean(np.square(all_HNR_out[featureCompareRange] - HNR[featureCompareRange]))
        
        # compensate for lookback
        full_MFCC = np.vstack((np.zeros((lookBackN*inputLenFrames, agent1.featureDim)), full_MFCC))
        full_HNR = np.vstack((np.zeros((lookBackN*inputLenFrames, 1)), full_HNR))
        L=full_MFCC.shape[0]
        temp = np.mean(np.square(utterance_MFCCs[0:L,:] - full_MFCC))
        episode_MFCC_errors = np.append(episode_MFCC_errors, temp)
        # print(episode_MFCC_error)
        # print(episode_HNR_error)
        # input()
        # print(full_MFCC)
        # print(all_synt_samples.shape)
        # print(full_MFCC.shape)
        # print(full_HNR.shape)
        # int(np.floor(MFCCs.shape[0]/inputLenFrames))
        # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")
        lastSyntWindow=int(np.floor((full_HNR.shape[0]-evalFeatLen)/inputLenFrames)+1)-lookBackN
        # print(MFCCs.shape)
        # print(lastSyntWindow)
        # input()
        #Fill the same buffer indices with synthesized data
        beg=lookBackN
        for ind in range(0,lastSyntWindow):
            # print(ind)
            bufInd=all_buffer_indices[ind]
            # print(bufInd)


            endi=beg*inputLenFrames+evalFeatLen
            # print(beg*inputLenFrames)
            # print(endi)

            agent1.synt_sequence_buffer[bufInd,:,:] = full_MFCC[beg*inputLenFrames-inputLenFrames*lookBackN:endi,:] # Lookback already compensated, full_MFCC starts at lookback*15
            agent1.synt_HNR_sequence_buffer[bufInd,:,:] = full_HNR[beg*inputLenFrames-inputLenFrames*lookBackN:endi,:]
            # agent1.reward_buffer[bufInd] = -episode_HNR_error - episode_MFCC_error

            beg=beg+1
            # print("Total memo use: " + str(psutil.virtual_memory().active))
            # print("Total used memo use: " + str(psutil.virtual_memory().used))
            # print("Filling sequences, buffer index is %s" % bufInd)

        # print("Finished")
        # print(bufInd)
        # print(agent1.buffer_counter)
        # Because HNR and MFCC tracking takes several windows, action buffer is further than feature buffer. This is equalized here.
        agent1.sequence_ends_buffer[bufInd]=1
        agent1.buffer_counter=agent1.buffer_counter-(len(all_buffer_indices)-lastSyntWindow)
        # print(agent1.sequence_ends_buffer[0:agent1.buffer_counter])
        # input()

        if i==lastWindow-1 and e > agent1.batch_size:
            if np.all(agent1.ongoing_sequences==0):
                
                agent1.choose_sequences(agent1.batch_size)
                agent1.actor.model.reset_states()
                agent1.critic.model.reset_states()
                agent1.reset_states()
                
            # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")

            while np.any(agent1.ongoing_sequences==1):
                # print(agent1.sequence_start_indices)
                # print(agent1.ongoing_sequences)
                # print(agent1.batch_going_on_index)

                batch_indices=agent1.sequence_start_indices+agent1.batch_going_on_index
                batch_indices=(batch_indices % agent1.buffer_capacity)
                energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actorOutTargets, next_actorOutTargets, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs = agent1.sample_buffer(batch_indices, agent1.batch_size)
                if all(agent1.ongoing_sequences==0):
                    break
                if TD_LEARNING:
                    critic_MFCC_loss, critic_HNR_loss, Q_loss, TD_loss, Q_current, actor_reco_loss, change_loss, actor_loss, actor_HNR_loss, actor_MFCC_loss, round2_MFCC_loss, round2_HNR_loss, action_match_loss, HNR_match_loss = agent1.learn_td(energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actorOutTargets, next_actorOutTargets, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs)
                else:
                    critic_MFCC_loss, critic_HNR_loss, Q_loss, TD_loss, Q_current, actor_reco_loss, change_loss, actor_loss, actor_HNR_loss, actor_MFCC_loss, round2_MFCC_loss, round2_HNR_loss, action_match_loss, HNR_match_loss = agent1.learn(energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actorOutTargets, next_actorOutTargets, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs)
                # np_critic_grads = [cg.numpy() for cg in critic_grad]
                # np_actor_grads = [ag.numpy() for ag in actor_grad]

                # critic_grad_min_value = [np.min(arr) for arr in np_critic_grads]
                # critic_grad_max_value = [np.max(arr) for arr in np_critic_grads]
                # critic_grad_mean_value = [np.mean(arr) for arr in np_critic_grads]

                # actor_grad_min_value = [np.min(arr) for arr in np_actor_grads]
                # actor_grad_max_value = [np.max(arr) for arr in np_actor_grads]
                # actor_grad_mean_value = [np.mean(arr) for arr in np_actor_grads]

                # critic_grad_stats = [critic_grad_min_value, critic_grad_max_value, critic_grad_mean_value]
                # actor_grad_stats = [actor_grad_min_value, actor_grad_max_value, actor_grad_mean_value]

                # all_critic_grad_stats.append(critic_grad_stats)
                # all_actor_grad_stats.append(actor_grad_stats)
                # all_actor_grads.append(np_actor_grads)

                # np.savez_compressed('%s/grads_episode%s_trainIte_%s.npz' % (output_folder, e, i),
                #     np_critic_grads=np_critic_grads, np_actor_grads=np_actor_grads)



                agent1.batch_going_on_index+=1
                # print(tf.executing_eagerly())
                if TD_LEARNING:
                    agent1.update_target(agent1.target_actor.model.variables, agent1.actor.model.variables, tau)
                    agent1.update_target(agent1.target_critic.model.variables, agent1.critic.model.variables, tau)

                outMFCC.append(full_MFCC)

                round2_MFCC_losses.append(round2_MFCC_loss.numpy())
                round2_HNR_losses.append(round2_HNR_loss.numpy())
                action_match_losses.append(action_match_loss.numpy())
                HNR_match_losses.append(HNR_match_loss.numpy())



                critic_MFCC_losses.append(critic_MFCC_loss.numpy())
                critic_HNR_losses.append(critic_HNR_loss.numpy())
                change_losses.append(change_loss.numpy())
                # print(Q_current)
                current_Q_values.append(Q_current.numpy())
                # print(Q_current.numpy())
                # input()
                TD_losses.append(TD_loss.numpy())
                actor_reco_losses.append(actor_reco_loss.numpy())
                actor_losses.append(actor_loss.numpy())
                actor_HNR_losses.append(actor_HNR_loss.numpy())
                actor_MFCC_losses.append(actor_MFCC_loss.numpy())
                Q_losses.append(Q_loss.numpy())

                # Clear all appended loss variables to free memory
       

            # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")

            all_round2_MFCC_losses.append(np.mean(round2_MFCC_losses))
            all_round2_HNR_losses.append(np.mean(round2_HNR_losses))
            all_action_match_losses.append(np.mean(action_match_losses))
            all_HNR_match_losses.append(np.mean(HNR_match_losses))

            all_critic_MFCC_losses.append(np.mean(critic_MFCC_losses))
            all_critic_HNR_losses.append(np.mean(critic_HNR_losses))
            all_TD_losses.append(np.mean(TD_losses))
            all_actor_losses.append(np.mean(actor_losses))
            all_change_losses.append(np.mean(change_losses))
            all_current_Q_values.append(np.mean(current_Q_values))
            all_actor_reco_losses.append(np.mean(actor_reco_losses))

            all_Q_losses.append(np.mean(Q_losses))
            all_actor_HNR_losses.append(np.mean(actor_HNR_losses))
            all_actor_MFCC_losses.append(np.mean(actor_MFCC_losses))
            # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")

            # Clear all appended loss variables to free memory
            round2_MFCC_losses.clear()
            round2_HNR_losses.clear()
            action_match_losses.clear()
            HNR_match_losses.clear()
            critic_MFCC_losses.clear()
            critic_HNR_losses.clear()
            change_losses.clear()
            current_Q_values.clear()
            TD_losses.clear()
            actor_reco_losses.clear()
            actor_losses.clear()
            actor_HNR_losses.clear()
            actor_MFCC_losses.clear()
            Q_losses.clear()
    else:
        print("Audio file was too short and it was skipped")
        #total_wav.append(OUT2)sa

    #loss=agent1.train(state, rewards, actions)
    #all_losses.append(loss)
    # all_rewards.append(total_reward/lastWindow)
    #print("total reward on episode {} episodes is {}".format(e, total_reward))
    #input("Press Enter to continue...")

    # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")
    if PLOT and (e%10)==0:
        axes_to_clear = ['MFCCLossAxes', 'TDLossAxes','lossAxes','actorLossAxes','PCAAxes','parameterAxes']
        for name, ax in axes_dict.items():
            if name in axes_to_clear:
                ax.cla()
    #axes_dict["lossAxes"].plot(all_rewards)
    #axes_dict["lossAxes"].plot(np.ones(100)*mean_reward)
        #axes_dict["MFCCLossAxes"].plot(all_critic_MFCC_losses)

        axes_dict["MFCCLossAxes"].legend(['Critic MFCC loss','Critic HNR loss'])

        axes_dict["MFCCLossAxes"].plot(episode_MFCC_errors  ,'g')
        axes_dict["MFCCLossAxes"].plot(all_critic_MFCC_losses,'r')
        axes_dict["MFCCLossAxes"].plot(all_actor_MFCC_losses,'k')
        axes_dict["MFCCLossAxes"].plot(range(0,len(all_MFCC_out_vs_in_errors)*TEST_INTERVAL,TEST_INTERVAL), all_MFCC_out_vs_in_errors,'y')
        axes_dict["MFCCLossAxes"].legend(['in_vs_out_train_MFCC','reco_vs_synt_MFCC','in vs reco MFCC train','synt_vs_in_mfcc_test'])
        # axes_dict["MFCCLossAxes"].set_ylim([0, 10])

        axes_dict["TDLossAxes"].plot(all_TD_losses,'b')
        axes_dict["TDLossAxes"].plot(all_Q_losses,'g')
        axes_dict["TDLossAxes"].legend(['TD loss', 'TD + reco loss'])

        axes_dict["lossAxes"].plot(all_critic_HNR_losses,'r--')
        axes_dict["lossAxes"].plot(all_actor_HNR_losses,'b--')
        # axes_dict["lossAxes"].plot(all_change_losses,'g--')
        axes_dict["lossAxes"].plot(range(0,len(HNR_all_critic_vs_out_errors_test)*TEST_INTERVAL,TEST_INTERVAL), HNR_all_critic_vs_out_errors_test,'r')
        axes_dict["lossAxes"].plot(range(0,len(HNR_all_critic_vs_in_errors_test)*TEST_INTERVAL,TEST_INTERVAL), HNR_all_critic_vs_in_errors_test,'b')
        axes_dict["lossAxes"].plot(range(0,len(all_HNR_out_vs_in_errors)*TEST_INTERVAL,TEST_INTERVAL), all_HNR_out_vs_in_errors,'k')
        axes_dict["lossAxes"].legend(['critic_vs_out_HNR','critic_vs_in_HNR','HNR_critic_vs_out_test','HNR_critic_vs_in_test','HNR_out_vs_in_test'])

        axes_dict["actorLossAxes"].plot(all_change_losses)
        axes_dict["actorLossAxes"].plot(all_actor_MFCC_losses)
        axes_dict["actorLossAxes"].plot(all_actor_HNR_losses)
        axes_dict["actorLossAxes"].plot(all_actor_reco_losses)

        axes_dict["actorLossAxes"].plot(all_round2_MFCC_losses)
        axes_dict["actorLossAxes"].plot(all_round2_HNR_losses)
        axes_dict["actorLossAxes"].plot(all_action_match_losses)
        axes_dict["actorLossAxes"].plot(all_HNR_match_losses)
        axes_dict["actorLossAxes"].legend(['all_change_losses','all_actor_MFCC_losses','all_actor_HNR_losses','all_actor_reco_losses = sum','all_round2_MFCC_losses', 'all_round2_HNR_losses', 'all_action_match_losses', 'all_HNR_match_losses'])

        # if all_critic_grad_stats:
        #     cgs=np.array(all_critic_grad_stats)
        #     ags=np.array(all_actor_grad_stats)
        #     for i in range(0,cgs.shape[2]):
                
        #         criticGradAxes[i].cla()
            
        #         # criticGradAxes[i].cla()
        #         criticGradAxes[i].plot(cgs[:,0:3,i])
        #         # actorGradAxes[i].cla()
        #     for i in range(0,ags.shape[2]):
        #         actorGradAxes[i].cla()
        #         actorGradAxes[i].plot(ags[:,0:3,i])
        #         # gradAxes[1].cla()
        #         # gradAxes[0].plot(ar[:,0:3])
        #         # gradAxes[1].plot(ar[:,3:6])
        #     actorGradFig.canvas.draw()
        #     actorGradFig.canvas.flush_events()
        #     criticGradFig.canvas.draw()
        #     criticGradFig.canvas.flush_events()

        # axes_dict["lossAxes"].legend(['critic_vs_out_zc','critic_vs_in_HNR','change','Critic_vs_out','Critic_vs_in','out_vs_in'])



        axes_dict["parameterAxes"].plot(all_parameter_errors)
        axes_dict["parameterAxes"].legend(['All parameter errors'])
        
        if not SQUEEZE_PLOTS:
            criticLossFig.canvas.draw()
            lossFig.canvas.draw()
            lossFig.canvas.flush_events()

            actorLossFig.canvas.draw()
            actorLossFig.canvas.flush_events()
            parameterFig.canvas.draw()
            parameterFig.canvas.flush_events()
        else:
            bigFig.canvas.draw()
            bigFig.canvas.flush_events()


    #outMFCC=np.concatenate(outMFCC, axis=0)

    if (e % 10) == 0:
        agent1.reduce_exp_noise();
        

    #agent1.plot_distr(state)
    #input("Press Enter to continue...")
    #input("Press Enter to continue...")
    if saveFiles:
        if (e % 100) == 0:
            print("Saving files and logging")
            print("Buffer index is %s" % bufInd)
            print("Going on episode %s" % e)
            print("Noise std is %s" % agent1.noise_std)

            # open_file = open(('%s/all_drawn_parameters.txt' % output_folder), "wb")
            # pickle.dump(all_drawn_parameters, open_file)
            # open_file.close()

            open_file = open(('%s/all_parameter_errors.txt' % output_folder), "wb")
            pickle.dump(all_parameter_errors, open_file)
            open_file.close()

            # open_file = open(('%s/all_parameter_errors_per_frame.txt' % output_folder), "wb")
            # pickle.dump(all_parameter_errors_per_frame, open_file)
            # open_file.close()

            # open_file = open(('%s/all_drawn_excitations.txt' % output_folder), "wb")
            # pickle.dump(all_drawn_excitations, open_file)
            # open_file.close()

            # open_file = open(('%s/all_drawn_HNR_in.txt'% output_folder), "wb")
            # pickle.dump(all_drawn_HNR_in, open_file)
            # open_file.close()

            # open_file = open(('%s/all_drawn_HNR_out.txt'% output_folder), "wb")
            # pickle.dump(all_drawn_HNR_out, open_file)
            # open_file.close()

            open_file = open(('%s/all_critic_MFCC_losses.txt'% output_folder), "wb")
            pickle.dump(all_critic_MFCC_losses, open_file)
            open_file.close()

            open_file = open(('%s/all_actor_MFCC_losses.txt'% output_folder), "wb")
            pickle.dump(all_actor_MFCC_losses, open_file)
            open_file.close()

            open_file = open(('%s/all_critic_MFCC_losses.txt'% output_folder), "wb")
            pickle.dump(all_critic_MFCC_losses, open_file)
            open_file.close()

            open_file = open(('%s/all_MEM.txt'% output_folder), "wb")
            pickle.dump(all_mems_used, open_file)
            open_file.close()

            if e>200:
                shutil.copyfile(('%s/all_MFCC_out_vs_in_errors.txt'% output_folder), ('%s/all_MFCC_out_vs_in_errors_bak.txt'% output_folder))

            open_file = open(('%s/all_MFCC_out_vs_in_errors.txt'% output_folder), "wb")
            pickle.dump(all_MFCC_out_vs_in_errors, open_file)
            open_file.close()

            if e>200:
                shutil.copyfile(('%s/all_HNR_out_vs_in_errors.txt'% output_folder), ('%s/all_HNR_out_vs_in_errors_bak.txt'% output_folder))

            open_file = open(('%s/all_HNR_out_vs_in_errors.txt'% output_folder), "wb")
            pickle.dump(all_HNR_out_vs_in_errors, open_file)
            open_file.close()

            open_file = open(('%s/all_change_losses.txt'% output_folder), "wb")
            pickle.dump(all_change_losses, open_file)
            open_file.close()

            open_file = open(('%s/all_critic_HNR_losses.txt'% output_folder), "wb")
            pickle.dump(all_critic_HNR_losses, open_file)
            open_file.close()

            open_file = open(('%s/all_rewards.txt'% output_folder), "wb")
            pickle.dump(all_rewards, open_file)
            open_file.close()

            # open_file = open('%s/all_actor_grad_stats.txt' % (output_folder), "wb")
            # pickle.dump(all_actor_grad_stats, open_file)
            # open_file.close()

            # open_file = open('%s/all_critic_grad_stats.txt' % (output_folder), "wb")
            # pickle.dump(all_critic_grad_stats, open_file)
            # open_file.close()

    start_test=time.process_time()

    
    if (e % 5000) == 0 or e == N_EPISODES-1:
        print('Trying to save here:')
        print(('%s/saved_actor_model_episode_%s.h5' % (output_folder, e)))
        agent1.actor.model.save_weights(('%s/saved_actor_model_episode_%s.h5' % (output_folder, e)))
        agent1.critic.model.save_weights(('%s/saved_critic_model_episode_%s.h5' % (output_folder, e)))

    if (e % TEST_INTERVAL) == 0 and not DO_NOT_TEST:

        # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")
        print('Testing')
        (all_HNR_out_vs_in_errors_per_word,
         HNR_all_critic_vs_in_errors_test_per_word,
         HNR_all_critic_vs_out_errors_test_per_word,
         E_all_out_vs_in_errors_test_per_word, 
         all_MFCC_out_vs_in_errors_per_word,
         all_parameter_errors_per_word,
         _MFCC_error_per_frame,
         _HNR_error_per_frame) = test_imitation(agent1, MFCCs_test, HNRs_test, ENERGIES_test, test_word_indices, TD_LEARNING, whitenData, PLOT, output_folder, artParamN, SQUEEZE_PLOTS, bigFig, axes_dict, get_features_HNR01, initializer, MFCC_dims, CORPUS, lookBackN, inFramesN, artParameters_test, save_wavs=0)

        all_HNR_out_vs_in_errors.append(np.mean(all_HNR_out_vs_in_errors_per_word))

        # if len(all_HNR_out_vs_in_errors)>20:
        #     if np.mean(all_HNR_out_vs_in_errors[-10:])<0.05 and all_HNR_out_vs_in_errors[-1]>0.07:
        #         print("kukkuluuruu")

        HNR_all_critic_vs_in_errors_test.append(np.mean(HNR_all_critic_vs_in_errors_test_per_word))
        HNR_all_critic_vs_out_errors_test.append(np.mean(HNR_all_critic_vs_out_errors_test_per_word))
        all_MFCC_out_vs_in_errors.append(np.mean(all_MFCC_out_vs_in_errors_per_word))
        all_parameter_errors.append(np.mean(all_parameter_errors_per_word))

        print("Testing took %s" % (time.process_time()-start_test))
        all_synt_samples=np.squeeze(all_synt_samples)
        audio = all_synt_samples * (2**15 - 1) / np.max(np.abs(all_synt_samples))
        # Convert to 16-bit data
        audio = audio.astype(np.int16)
        # if saveFiles:
        #     write(("%s/episode{}.wav".format(e) % output_folder), 16000, audio)
        # print(agent1.learn._list_all_concrete_functions_for_serialization())
        # print(len(agent1.learn._list_all_concrete_functions_for_serialization()))

        # print(len(agent1.predict_A._list_all_concrete_functions_for_serialization()))
        if not CLUSTER:
            play_obj = sa.play_buffer(audio, 1, 2, 16000)
            plt.pause(0.1)
        #
        # Wait for playback to finish before exiting
        # play_obj.wait_done()
if PLOT:
    plt.show()

print("Whole training took %s" % (time.process_time() - start_train))
