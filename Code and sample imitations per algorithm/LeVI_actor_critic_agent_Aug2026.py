from config_15frame_noLB import inputLenFrames, orig_posit, artParamNTot, tau, artDim, timeVec, episodes
import numpy as np
import tensorflow as tf
import pickle
import copy
import sys
from tensorflow.keras import layers, models
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, Flatten, Bidirectional, Concatenate, Embedding, Dense, Dropout, LSTM, concatenate, TimeDistributed, Conv1D, GRU, Lambda, BatchNormalization, RepeatVector, Reshape
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from helpFunctions2 import resetTube, scale_parameters_to_01_V1
import pysynthesizeAndMFCC2 as pysy
# import psutil, os



class Actor(object):
    def __init__(self, MOD, artParamN, featureDim, lookBackN, inFramesN):

        layerNorm = tf.keras.layers.LayerNormalization(axis=1)
        syntLen=inputLenFrames #Add 30 ms, so after MFCC, we get the same length out
        timeStepSamples = 0.1*16000;

        sequenceIn = Input(shape=(inputLenFrames*inFramesN,featureDim))

        lstm1_h_in = Input(shape=(16,))
        lstm1_c_in = Input(shape=(16,))

        # LSTM2_init_states = [initial_states[2], initial_states[3]]
        # LSTM3_init_states = [initial_states[4], initial_states[5]]

        HNR_in = Input(shape=(inputLenFrames*inFramesN,1))

        artIn = Input(shape=3*artParamNTot)
        concatIn=Concatenate(axis=2)([sequenceIn, HNR_in])
        # #artIn = BatchNormalization(axis=1)(artIn)
        sequence=Flatten()(concatIn)

        artflat=Dense(3*artParamNTot,activation='relu')(artIn)

        concat = Concatenate()([sequence, artflat])
        #x=LSTM(256,activation='tanh')(sequence)
        #sequence=Flatten()(sequence)
        x=Dense(64,activation='relu')(concat)
        x=Dense(64,activation='relu')(x)
        x=Dense(64,activation='relu')(x)
        x = layerNorm(x)
        fullTargetsOut = Dense(artParamN*2, activation='sigmoid')(x)
        
        #Excitation
        if MOD=='bidi' or MOD=='bidi_longer':
            l1 = Bidirectional(LSTM(16, activation='sigmoid', return_sequences=True))(HNR_in)
        if MOD=='norm' or MOD=='norm_longer':
            l1, lstm1_h_out, lstm1_c_out = LSTM(16, activation='tanh', return_sequences=True, return_state=True)(HNR_in, initial_state=[lstm1_h_in, lstm1_c_in])
        if MOD=='bidi_concatExi':
            l1 = Bidirectional(LSTM(16, activation='sigmoid', return_sequences=True))(concatIn)
        # l2 = LSTM(128, activation='sigmoid', return_sequences=True)(l1)
        #x2 = Dense(32, activation='sigmoid',kernel_regularizer='l2', kernel_initializer=last_init)(ZC_in)
        # x3 = BatchNormalization(axis=-1)(l1)
        x3 = Dense(3, activation='softmax')
        
        x3 = TimeDistributed(x3,name="EXI_td")(l1)
        # x4 = Reshape([30])(x3)
        


        # excitation_outs=x3
        excitation_outs = tf.slice(x3,begin=[0,lookBackN*inputLenFrames,0],size=[-1,inputLenFrames,-1])
        # excitation_outs = layerNorm(excitation_outs)
        # excitation_outs = tf.slice(x3,begin=[0,0,0],size=[-1,15,-1])
        #excitation_outs = Lambda(lambda x: x * 2)(x3)
        #model = Model(sequence, outputs)
        # actor_lstm_states_out = [lstm1_h, lstm1_c]
        self.model = Model([sequenceIn, artIn, HNR_in, lstm1_h_in, lstm1_c_in], [fullTargetsOut, excitation_outs, lstm1_h_out, lstm1_c_out])

        self.opt = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)


class Critic(object):
    def __init__(self, TD_LEARNING, evalFeatLen, artParamN, featureDim, inFramesN):

        if TD_LEARNING:
            sequenceIn = Input(shape=(inputLenFrames*inFramesN,featureDim))
            MFCC_part = Flatten()(sequenceIn)
            # MFCC_part = Dense(15*12,activation='relu')(MFCC_part)
            
            HNR_in = Input(shape=(inputLenFrames*inFramesN,1))
            HNR_part = Flatten()(HNR_in)
            # HNR_part = Dense(15,activation='relu')(HNR_part)
            seqflat=Concatenate(axis=1)([MFCC_part, HNR_part])   


        artIn = Input(shape=3*artParamNTot)
        artflat1=Dense(3*artParamNTot,activation='relu')(artIn)
        artflat2=Dense(3*artParamNTot,activation='relu')(artIn)
        #concat1 = Concatenate()([seqflat, artflat])
        #
        lstm1_h_in = Input(shape=(64,))
        lstm1_c_in = Input(shape=(64,))
        LSTM1_init_states = [lstm1_h_in, lstm1_c_in]

        lstm2_h_in = Input(shape=(64,))
        lstm2_c_in = Input(shape=(64,))
        LSTM2_init_states = [lstm2_h_in, lstm2_c_in]


        targetsIn = Input(shape=artParamNTot*2)
        # action_input = Input(shape=(artDim))
        targetsIn1 = Dense(3*artParamNTot, activation="relu")(targetsIn) # Same amount of input nodes for action, state and env
        targetsIn2 = Dense(3*artParamNTot, activation="relu")(targetsIn) # Same amount of input nodes for action, state and env



        excitation_in = Input(shape=(inputLenFrames,3))
        # excitation_in = BatchNormalization(axis=1)(excitation_in)
        excitation_flat=Flatten()(excitation_in)
        excitation_out1 = Dense(20*artParamNTot, activation="relu")(excitation_flat)
        excitation_out2 = Dense(3*artParamNTot, activation="relu")(excitation_flat)

        concat = Concatenate()([artflat1, targetsIn1, excitation_out1])
        # concat = BatchNormalization(axis=1)(concat)
        #repcat=RepeatVector(13)(concat)
        # D=Dense(64,activation='relu')(concat)
        # D=Dense(64,activation='relu')(D)
        # repcat=RepeatVector(15)(concat)
        # LSTM1=LSTM(32,activation='sigmoid', return_sequences=True)(repcat)
        # LSTM1=LSTM(32,activation='sigmoid', return_sequences=True)(LSTM1)
        # x=Dense(1,activation='linear')
        # HNR_out = TimeDistributed(x, name="HNRout")(LSTM1)
        # HNR_out=Reshape([15,1])(HNR_out)
        #LSTM1=Dense(128,activation='sigmoid')(LSTM1)
        #LSTM2=LSTM(64,activation='sigmoid', return_sequences=True)(LSTM1)
        #LSTM3=LSTM(64,activation='sigmoid', return_sequences=True)(LSTM2)
        #x=Dense(64,activation='sigmoid')(LSTM1)
        #x2=Dense(1,activation='linear')
        #ZC_out=TimeDistributed(x2)(LSTM2)
        # # LSTM1 = BatchNormalization(axis=1)(LSTM1)
        D=Dense(64,activation='relu')(concat)
        D=Dense(64,activation='relu')(D)

        HNR_out=Dense(evalFeatLen,activation='linear')(D)
        HNR_out=Reshape([evalFeatLen,1],name="HNR_out")(HNR_out)        

        concat2 = Concatenate()([artflat2, targetsIn2, excitation_out2])
        # concat = Concatenate()([artflat, action_out, excitation_out])
        #x=LSTM(256,activation='tanh')(embedding(sequence))
        #x=LSTM(256,activation='tanh')(sequence)
        #sequence=Flatten()(sequence)

        repcat=RepeatVector(evalFeatLen)(concat2)

        LSTM1, lstm1_h, lstm1_c = LSTM(64,activation='tanh', return_sequences=True, return_state=True)(repcat, initial_state=LSTM1_init_states)
        LSTM2, lstm2_h, lstm2_c = LSTM(64,activation='tanh', return_sequences=True, return_state=True)(LSTM1, initial_state=LSTM2_init_states)
        # c1 = Conv1D(64, 4, activation='sigmoid', padding='same')(LSTM2)
        # c2 = Conv1D(64, 4, activation='sigmoid', padding='same')(c1)
        critic_lstm_states_out = [lstm1_h, lstm1_c,lstm2_h,lstm2_c]
        x=Dense(featureDim,activation='linear')
        MFCC_out = TimeDistributed(x, name="MFCCout")(LSTM2)

        if TD_LEARNING:
            FlattenedMFCCOut =Flatten()(MFCC_out)
            FlattenedHNROut =Flatten()(HNR_out)
            Q_in = Concatenate()([seqflat, FlattenedMFCCOut, FlattenedHNROut, artflat2])

            Q_out=Dense(64,activation='relu')(Q_in)
            Q_out=Dense(64,activation='relu')(Q_out)
            Q_out=Dense(1,activation='linear',name='Q_out')(Q_out)
        

        # LSTM3=LSTM(64,activation='sigmoid', return_sequences=True)(repcat)
        # x=Dense(1,activation='linear')
        # ZC_out = TimeDistributed(x)(LSTM3)
        # x=Dense(64,activation='sigmoid')(concat)
        # x=Dense(64,activation='sigmoid')(x)
        # x=Dense(13*self.featureDim,activation='linear')(x)
        #mean_outs=Reshape([13,self.featureDim])(x)
        #mean_outs = TimeDistributed(x)(LSTM2)

        #model = Model(sequence, outputs)
        if TD_LEARNING:
            self.model = Model([artIn, excitation_in, targetsIn, sequenceIn, HNR_in, lstm1_h_in, lstm1_c_in, lstm2_h_in, lstm2_c_in], [MFCC_out, HNR_out, Q_out, critic_lstm_states_out])
        else:
            self.model = Model([artIn, excitation_in, targetsIn, lstm1_h_in, lstm1_c_in, lstm2_h_in, lstm2_c_in], [MFCC_out, HNR_out,critic_lstm_states_out])
            
        self.opt = tf.keras.optimizers.Adam(learning_rate=0.001,clipnorm=1.0)
        #self.model.compile(optimizer=self.opt, loss='mse')
    
class agent():
    def __init__(self, TD_LEARNING, GAMMA, MOD, evalFeatLen,  whitenData, output_folder, artParamN, MFCC_dims, lookBackN, inFramesN, INVERT_SELF, SELF_WEIGHT, ONLY_BABBLE, CONTRASTIVE_LOSS, CONTRASTIVE_LOSS_WEIGHT, initF0):
        self.gamma = GAMMA
        self.batch_size = 32
        self.featureDim = MFCC_dims.stop - MFCC_dims.start
        self.actor=Actor(MOD, artParamN, self.featureDim, lookBackN, inFramesN)
        self.target_actor=Actor(MOD, artParamN, self.featureDim, lookBackN, inFramesN)
        self.critic=Critic(TD_LEARNING, evalFeatLen, artParamN, self.featureDim, inFramesN)
        self.noise_std=0.5
        self.initF0=initF0
        self.index=None
        self.INVERT_SELF=INVERT_SELF
        self.ONLY_BABBLE=ONLY_BABBLE
        self.CONTRASTIVE_LOSS = CONTRASTIVE_LOSS
        self.CONTRASTIVE_LOSS_WEIGHT = CONTRASTIVE_LOSS_WEIGHT
        self.self_weight=SELF_WEIGHT
        self.lookBackN=lookBackN
        
        self.target_critic=Critic(TD_LEARNING, evalFeatLen, artParamN, self.featureDim, inFramesN)
        self.prevIndex=None
        self.buffer_capacity = 10000
        self.buffer_counter = 0
        self.whitenData=whitenData
        self.output_folder=output_folder
        self.TD_LEARNING=TD_LEARNING
        self.MOD = MOD
        self.evalFeatLen = evalFeatLen
        self.artParamN=artParamN
        self.actorOutTargets=None
        self.synthesisFs=16000
        self.sequence_start=0
        self.sequence_end=0
        self.sequence_start_indices=np.zeros((1,self.batch_size))
        self.ongoing_sequences=np.zeros((1,self.batch_size))
        self.batch_going_on_index = 0

        self.last_state_h=tf.Variable(tf.zeros([self.batch_size,16]))
        self.last_state_c=tf.Variable(tf.zeros([self.batch_size,16]))

        self.last_state_h_1=tf.Variable(tf.zeros([1,16]))
        self.last_state_c_1=tf.Variable(tf.zeros([1,16]))

        self.critic_lstm1_last_state_h = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.critic_lstm1_last_state_c = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.critic_lstm2_last_state_h = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.critic_lstm2_last_state_c = tf.Variable(tf.zeros([self.batch_size, 64]))

        self.target_critic_lstm1_last_state_h = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.target_critic_lstm1_last_state_c = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.target_critic_lstm2_last_state_h = tf.Variable(tf.zeros([self.batch_size, 64]))
        self.target_critic_lstm2_last_state_c = tf.Variable(tf.zeros([self.batch_size, 64]))

        self.critic_lstm1_last_state_h_1 = tf.Variable(tf.zeros([1, 64]))
        self.critic_lstm1_last_state_c_1 = tf.Variable(tf.zeros([1, 64]))
        self.critic_lstm2_last_state_h_1 = tf.Variable(tf.zeros([1, 64]))
        self.critic_lstm2_last_state_c_1 = tf.Variable(tf.zeros([1, 64]))

        self.reset()
        # Instead of list of tuples as the exp.replay concept go
        # We use different np.arrays for each tuple element
        self.MFCC_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,self.featureDim), dtype='f')
        self.state_art_buffer = np.zeros((self.buffer_capacity, 3*artParamNTot), dtype='f')

        self.next_MFCC_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,self.featureDim), dtype='f')
        self.next_state_art_buffer = np.zeros((self.buffer_capacity, 3*artParamNTot), dtype='f')

        self.excitation_buffer = np.zeros((self.buffer_capacity, timeVec,3), dtype='f')  
        self.action_buffer = np.zeros((self.buffer_capacity, artParamNTot*2), dtype='f')
        self.next_action_buffer = np.zeros((self.buffer_capacity, artParamNTot*2))       
        self.reward_buffer = np.zeros((self.buffer_capacity, 1), dtype='f')
        self.sequence_starts_buffer = np.zeros((self.buffer_capacity, 1), dtype='f')
        self.sequence_ends_buffer = np.zeros((self.buffer_capacity, 1), dtype='f')
        self.synt_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,self.featureDim), dtype='f')
        self.HNR_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,1), dtype='f')
        self.next_HNR_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,1), dtype='f')
        self.synt_HNR_sequence_buffer = np.zeros((self.buffer_capacity, inputLenFrames*inFramesN,1), dtype='f')
        self.E_buffer = np.zeros((self.buffer_capacity, 1), dtype='f')
        self.state_h_buffer = np.zeros((self.buffer_capacity, 16), dtype='f')
        self.state_c_buffer = np.zeros((self.buffer_capacity, 16), dtype='f')
        self.last_state_h_buffer = np.zeros((self.buffer_capacity, 16), dtype='f')
        self.last_state_c_buffer = np.zeros((self.buffer_capacity, 16), dtype='f')

        #Set weights equal
        self.target_actor.model.set_weights(self.actor.model.get_weights())
        self.target_critic.model.set_weights(self.critic.model.get_weights())


        self.MFCCweights = tf.concat([tf.constant([10.0]), tf.ones([self.featureDim - 1])], axis=0)
        self.MFCCweights = tf.reshape(self.MFCCweights, [1, 1, -1])

    @tf.function
    def update_target(self, target_weights, weights, tau):
        for (a, b) in zip(target_weights, weights):
            a.assign(b * tau + a * (1 - tau))

    @tf.function
    def predict_critic(self, input, TD_LEARNING):
        if TD_LEARNING:
            out1, out2, out3, out4 = self.critic.model(input, training=False)
        else:
            out1, out2, out3 = self.critic.model(input, training=False)
            
        return out1, out2, out3

    @tf.function
    def predict_A(self, input):
        out1, out2, out3, out4 = self.actor.model(input, training=False)
        return out1, out2, out3, out4

    def reduce_exp_noise(self):
        self.noise_std -= 0.001
        self.noise_std = np.maximum(self.noise_std,0)

    def reset(self):
        self.tubeStatus, self.exiStatus, self.pitchStatus = resetTube(self.initF0)

        self.posit=copy.deepcopy(orig_posit)
        self.velo=np.zeros(9)
        self.acc=np.zeros(9)
        self.current_excitation=0
        #whiten, because they will be part of state, fed to the DNN
        self.velo=self.velo-self.whitenData.velMean
        self.velo=self.velo/self.whitenData.velSD

        #acc=copy.deepcopy(accSyn)
        self.acc=self.acc-self.whitenData.accMean
        self.acc=self.acc/self.whitenData.accSD

        self.MFCCsequence=[]
        self.HNRsequence=[]
        self.stateArt=[]
        self.excitation=[]
        self.action=[]
        self.targetVec=[]
        self.reset_states()

    def reset_states(self):
        self.last_state_h.assign(tf.zeros([self.batch_size, 16]))
        self.last_state_c.assign(tf.zeros([self.batch_size, 16]))

        self.last_state_h_1.assign(tf.zeros([1, 16]))
        self.last_state_c_1.assign(tf.zeros([1, 16]))

        self.critic_lstm1_last_state_h.assign(tf.zeros([self.batch_size, 64]))
        self.critic_lstm1_last_state_c.assign(tf.zeros([self.batch_size, 64]))
        self.critic_lstm2_last_state_h.assign(tf.zeros([self.batch_size, 64]))
        self.critic_lstm2_last_state_c.assign(tf.zeros([self.batch_size, 64]))

        self.critic_lstm1_last_state_h_1.assign(tf.zeros([1, 64]))
        self.critic_lstm1_last_state_c_1.assign(tf.zeros([1, 64]))
        self.critic_lstm2_last_state_h_1.assign(tf.zeros([1, 64]))
        self.critic_lstm2_last_state_c_1.assign(tf.zeros([1, 64]))

    def choose_action(self, MFCCin, HNRin, episodeN, use_noise=1):

        # print(targetPosit.flatten())
        # print(targetTime.flatten())
        # self.targetVec = np.concatenate((targetPosit.flatten(), targetTime.flatten()/25))
        # self.targetVec = self.targetVec[np.newaxis, ...]
        # print(self.targetVec)
        # input()

        self.MFCCsequence = MFCCin[np.newaxis, ...]
        self.HNRsequence = HNRin[np.newaxis, ...]
        # self.HNRsequence = np.repeat(self.HNRsequence, 10,axis=0)

        self.stateArt = np.array([*self.posit,*self.velo,*self.acc],ndmin=2)
        # self.stateArt = np.repeat(self.stateArt, 10,axis=0)

        # [par_actions, excitation] = self.actor.model([self.stateSequence, self.stateArt, self.stateHNR])# self.ou_noise()
        # starti = time.process_time()

        if np.isnan(self.stateArt).any():
            open_file = open(('%s/nan_debug_before_predicting.txt'% self.output_folder), "wb")
            self.actor.model.save_weights(('%s/debug_before_predict_saved_actor_model_episode_%s.h5' % (self.output_folder, episodeN)))
            self.critic.model.save_weights(('%s/debug_before_predict_saved_critic_model_episode_%s.h5' % (self.output_folder, episodeN)))
            pickle.dump([self.stateArt], open_file)
            open_file.close()
            sys.exit("Nan before predict")


        self.prev_state_h=self.last_state_h_1.numpy()
        self.prev_state_c=self.last_state_c_1.numpy()

        [par_actions, excitation, lstm_states_out1, lstm_states_out2] = self.predict_A([self.MFCCsequence, self.stateArt, self.HNRsequence, self.last_state_h_1, self.last_state_c_1])

        self.last_state_h_1.assign(tf.stop_gradient(tf.identity(lstm_states_out1)))
        self.last_state_c_1.assign(tf.stop_gradient(tf.identity(lstm_states_out2)))
        par_actions_np=par_actions.numpy()
        excitation_np=excitation.numpy()[0]
        del par_actions, excitation, lstm_states_out1, lstm_states_out2
        # gc.collect()
        # print("Concrete functions in actor model:",len(self.predict_A._list_all_concrete_functions_for_serialization()))
        # print("Concrete functions in actor model:", len(self.actor.model._concrete_functions))
        # del lstm_states_out

        # par_actions=np.random.normal(0,self.noise_std,[1,self.artParamN*2])
        # excitation = np.random.normal(0,self.noise_std*2,[timeVec,3])
        # print(self.HNRsequence)
        # print(excitation)

        if np.isnan(par_actions_np).any() or np.isnan(excitation_np).any():
            open_file = open(('%s/nan_debug_after_predicting.txt'% self.output_folder), "wb")
            self.actor.model.save_weights(('%s/debug_after_predict_saved_actor_model_episode_%s.h5' % (self.output_folder, episodeN)))
            self.critic.model.save_weights(('%s/debug_after_predict_saved_critic_model_episode_%s.h5' % (self.output_folder, episodeN)))
            pickle.dump([self.MFCCsequence, self.stateArt, self.HNRsequence, excitation_np, par_actions_np], open_file)
            open_file.close()
            sys.exit("Nan after predict")
        # par_actions=par_actions[0,:]
        # excitation=excitation[0,:]
        # self.stateArt=self.stateArt[0,:]
        # self.MFCCsequence = self.MFCCsequence[0,:]
        # self.HNRsequence = self.HNRsequence[0,:]


        # print("Time %s" % (time.process_time()-starti))
        # excitation = self.actor.model( self.stateZC)# self.ou_noise()
        # print(excitation)
        log_excitation=np.log(excitation_np/(1-excitation_np)) + use_noise*np.random.normal(0,self.noise_std*2,[timeVec,3])
        excitation_np=1/(1+np.exp(-log_excitation))
        # print(excitation)
        # input()
        #excitation = excitation + use_noise*np.random.normal(0,self.noise_std*2,[timeVec,3])
        sum_of_rows = excitation_np.sum(axis=1)
        # print(sum_of_rows)

        self.excitation = excitation_np / sum_of_rows[:, np.newaxis]
        # print(excitation)
        # print(self.stateZC)
        # print(excitation)
        # print('exi in choose_action')
        #excitation = excitation + use_noise*np.random.normal(0,self.noise_std*2,timeVec)
        #print(excitation)
        #print(' noise added')
        par_actions_np = par_actions_np + use_noise*np.random.normal(0,self.noise_std,2*self.artParamN)
        par_actions_np = np.clip(par_actions_np,0,1)

        # self.action=par_actions


        #print(means)
        return par_actions_np, self.excitation

    def act(self, action, excitation, fill_buffer=1):

        #Dewhiten back to feed to model
        veloSyn=copy.deepcopy(self.velo)
        veloSyn= veloSyn*self.whitenData.velSD
        veloSyn=veloSyn+self.whitenData.velMean

        accSyn=copy.deepcopy(self.acc)
        accSyn= accSyn*self.whitenData.accSD
        accSyn=accSyn+self.whitenData.accMean

        targetTime=np.ones(9)*15

        targetPosit=copy.deepcopy(orig_posit)
        targetPosit[0:9]=action[0,0::2]
        targetTime[0:9]=np.round(action[0, 1::2]*20+10)
        maxes=np.argmax(excitation,axis=1)
        newExcitation=np.zeros(excitation.shape[0])
        newExcitation[0]=self.current_excitation
        for ei in range(0,excitation.shape[0]):

            if excitation[ei,maxes[ei]]>0:
                newExcitation[ei]=maxes[ei]
                self.current_excitation=maxes[ei]
            else:
                newExcitation[ei]=self.current_excitation

        # excitationToModel = newExcitation.astype(np.int16)
        excitationToModel = newExcitation.astype(np.float64)
# 

        # if np.isnan(self.posit).any() or np.isnan(veloSyn).any() or np.isnan(accSyn).any() or np.isnan(targetPosit).any() or np.isnan(targetTime).any() or np.isnan(timeVec).any() or np.isnan(excitationToModel).any():
        #     print_all(self.tubeStatus, self.exiStatus, self.pitchStatus)
        #     open_file = open(('%s/nan_debug_before_synthesis.txt'% self.output_folder), "wb")
        #     pickle.dump([self.posit, veloSyn, accSyn, targetPosit, targetTime, timeVec, excitationToModel], open_file)
        #     open_file.close()
        #     sys.exit("Nan before synthesis")

        # print_all(self.tubeStatus, self.exiStatus, self.pitchStatus)
        befPosit=copy.deepcopy(self.posit)
        befVelo=copy.deepcopy(veloSyn)
        befAcc=copy.deepcopy(accSyn)
        exciSize=np.asarray([excitationToModel.shape[0],1]).astype(np.int32)
        synt_MFCC, synt_samples, parameters, areas, pitchTrajectory = pysy.synthesizeAndMFCC2(self.synthesisFs,self.posit, veloSyn, accSyn, targetPosit, targetTime, timeVec, excitationToModel,exciSize, self.pitchStatus, self.tubeStatus, self.exiStatus,0.001)

        self.nextTargetVec = np.concatenate((targetPosit.flatten(), targetTime.flatten()/25))

        # if np.isnan(self.posit).any() or np.isnan(veloSyn).any() or np.isnan(accSyn).any() or np.isnan(synt_samples).any() or np.isnan(parameters).any() or np.isnan(pitchTrajectory).any():
        #     open_file = open(('%s/nan_debug_after_synthesis.txt'% self.output_folder), "wb")
        #     print_all(self.tubeStatus, self.exiStatus, self.pitchStatus)
            
        #     pickle.dump([self.posit, veloSyn, accSyn, targetPosit, targetTime, timeVec, excitationToModel, synt_samples, parameters, pitchTrajectory, befPosit, befVelo, befAcc], open_file)
        #     open_file.close()
        #     sys.exit("Nan after synthesis")

        # synt_MFCC[np.isnan(synt_MFCC)] = 0
        # synt_MFCC[np.isinf(synt_MFCC)] = 0
        # print('Old Matlab MFCC')
        # print(synt_MFCC)


        self.velo=copy.deepcopy(veloSyn)
        self.velo=self.velo-self.whitenData.velMean
        self.velo=self.velo/self.whitenData.velSD

        self.acc=copy.deepcopy(accSyn)
        self.acc=self.acc-self.whitenData.accMean
        self.acc=self.acc/self.whitenData.accSD

        self.nextStateArt = np.array([*self.posit,*self.velo,*self.acc],ndmin=2)

        index=0
        if fill_buffer:
            index = self.buffer_counter % self.buffer_capacity
            self.prevIndex = (self.buffer_counter-1) % self.buffer_capacity
            self.state_art_buffer[index] = self.stateArt
            self.next_state_art_buffer[index] = self.nextStateArt
            self.sequence_starts_buffer[index] = self.sequence_start

            # self.targetVec_buffer[index] = self.targetVec
            # self.nextTargetVec_buffer[index] = self.nextTargetVec
            # self.E_buffer[index]=frameEnergy
            # self.synt_sequence_buffer[index] = synt_MFCC
            # self.synt_HNR_sequence_buffer[index] = synt_HNR
            # self.HNR_sequence_buffer[index] = self.prevStateHNR
            self.state_h_buffer[index] = self.prev_state_h
            self.state_c_buffer[index] = self.prev_state_c
            self.last_state_h_buffer[index] = self.last_state_h_1.numpy()
            self.last_state_c_buffer[index] = self.last_state_c_1.numpy()

            self.excitation_buffer[index] = self.excitation
            self.action_buffer[index] = self.action
            
            # self.reward_buffer[index] = reward

            self.MFCC_sequence_buffer[index] = self.MFCCsequence # Prev, because the full MFCC and ZC comes from previous window
            self.HNR_sequence_buffer[index] = self.HNRsequence


            if self.buffer_counter > 0:
                self.next_MFCC_sequence_buffer[self.prevIndex] = self.MFCCsequence
                self.next_HNR_sequence_buffer[self.prevIndex] = self.HNRsequence
                self.next_action_buffer[self.prevIndex] = self.action

            self.sequence_ends_buffer[index]=0 #1 filled in the loop filled later
            self.buffer_counter += 1

        return synt_samples, parameters, index, pitchTrajectory

    def choose_sequences(self, batch_size):
        # print("Selecting sequences from a buffer of size  %s" % self.buffer_counter)
        sequence_starts=np.where(self.sequence_starts_buffer==1)[0]
        chosen_sequences=np.random.choice(sequence_starts, size=batch_size, replace=False)
        self.sequence_start_indices=chosen_sequences
        self.ongoing_sequences = np.ones(batch_size)
        self.batch_going_on_index = 0
        

    def sample_buffer(self, batch_indices, batch_size):

        record_range = min(self.buffer_counter-30, self.buffer_capacity)

        # print("Sampling from buffer of, %s actions" % self.buffer_counter)
        sequence_ends=np.where(self.sequence_ends_buffer==1)[0]
        ended_now=np.array([])
        if self.batch_going_on_index>0:
            ended_now = np.where(np.isin(batch_indices, sequence_ends))[0]
            self.ongoing_sequences[ended_now]=0
            # print(ended)

        synt_sequences = self.synt_sequence_buffer[batch_indices]
        HNR_sequences = self.HNR_sequence_buffer[batch_indices]
        synt_HNR_sequences = self.synt_HNR_sequence_buffer[batch_indices]
        state_sequences = self.MFCC_sequence_buffer[batch_indices]
        state_arts = self.state_art_buffer[batch_indices]
        actions = self.action_buffer[batch_indices]
        next_actions = self.next_action_buffer[batch_indices]
        rewards = self.reward_buffer[batch_indices]
        next_state_sequences = self.next_MFCC_sequence_buffer[batch_indices]
        next_HNR_sequences = self.next_HNR_sequence_buffer[batch_indices]
        next_state_arts = self.next_state_art_buffer[batch_indices]
        terminal = self.sequence_ends_buffer[batch_indices]
        state_hs = self.state_h_buffer[batch_indices]
        state_cs = self.state_c_buffer[batch_indices]
        next_state_hs = self.last_state_h_buffer[batch_indices]
        next_state_cs = self.last_state_c_buffer[batch_indices]

        
        excitations = self.excitation_buffer[batch_indices]

        ended=self.ongoing_sequences==0
        if sum(ended)>0:
            synt_sequences[ended] = np.zeros_like(synt_sequences[ended])
            HNR_sequences[ended] = np.zeros_like(HNR_sequences[ended])
            synt_HNR_sequences[ended] = np.zeros_like(synt_HNR_sequences[ended])
            state_sequences[ended] = np.zeros_like(state_sequences[ended])
            state_arts[ended] = np.zeros_like(state_arts[ended])
            actions[ended] = np.zeros_like(actions[ended])
            next_actions[ended] = np.zeros_like(next_actions[ended])
            rewards[ended] = np.zeros_like(rewards[ended])
            next_state_sequences[ended] = np.zeros_like(next_state_sequences[ended])
            next_HNR_sequences[ended] = np.zeros_like(next_HNR_sequences[ended])
            next_state_arts[ended] = np.zeros_like(next_state_arts[ended])
            terminal[ended] = np.zeros_like(terminal[ended])
            state_hs[ended] = np.zeros_like(state_hs[ended])
            state_cs[ended] = np.zeros_like(state_cs[ended])
            excitations[ended] = np.zeros_like(excitations[ended])


        # synt_sequences = tf.convert_to_tensor(synt_sequences)
        # HNR_sequences = tf.convert_to_tensor(HNR_sequences)
        # synt_HNR_sequences = tf.convert_to_tensor(synt_HNR_sequences)
        # state_sequences = tf.convert_to_tensor(state_sequences)
        # state_arts = tf.convert_to_tensor(state_arts)
        # actions = tf.convert_to_tensor(actions)
        # next_actions = tf.convert_to_tensor(next_actions)
        # rewards = tf.convert_to_tensor(rewards)
        # next_state_sequences = tf.convert_to_tensor(next_state_sequences)
        # next_HNR_sequences = tf.convert_to_tensor(next_HNR_sequences)
        # next_state_arts = tf.convert_to_tensor(next_state_arts)
        # terminal = tf.convert_to_tensor(terminal)
        # state_hs = tf.convert_to_tensor(state_hs)
        # state_cs = tf.convert_to_tensor(state_cs)
        # excitations = tf.convert_to_tensor(excitations)
        
  

        energies=0
        #print(state_sequences)
        #state_sequences=state_sequences.reshape((batch_size,inputLenFrames*2,self.featureDim))
        #print(state_sequences)
        #input("Press Enter to continue...")
        #next_state_sequences=next_state_sequences.reshape((batch_size,inputLenFrames*2,self.featureDim))

        rewards = np.reshape(rewards, (batch_size, 1, 1))
        terminals = np.reshape(terminal, (batch_size, 1))

        return energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actions, next_actions, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs

    @tf.function
    def learn(self, energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actions, next_actions, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs):


        # Train critic
        with tf.GradientTape() as tape:

            [reco_MFCC, reco_HNR, critic_states_out] = self.critic.model([state_arts, excitations, actions, self.critic_lstm1_last_state_h, self.critic_lstm1_last_state_c, self.critic_lstm2_last_state_h, self.critic_lstm2_last_state_c], training=True)   
            TD_loss=tf.constant(0)
            Q_current=tf.constant(0)

            # current_actor_MFCC_loss = tf.math.reduce_mean(tf.math.square(state_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+15,:] - reco_MFCC))
            # current_HNR_loss = tf.math.reduce_mean(tf.math.square(HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+15] - reco_HNR[:,0:15,0]))

            mask = tf.reduce_any(tf.not_equal(synt_sequences, 0), axis=[1, 2])  # True for non-zero sequences
            mask = tf.cast(mask, tf.float32)  # Convert to float for multiplication

            target_MFCC = synt_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]
            weighted_sq_error = tf.square(target_MFCC - reco_MFCC) * self.MFCCweights
            reco_MFCC_loss2 = tf.math.reduce_mean(weighted_sq_error, axis=[1,2])

            # print(reco_MFCC_loss2)
            reco_HNR_loss2 = tf.math.reduce_mean(tf.math.square(synt_HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]- reco_HNR), axis=[1,2])
            # reco_HNR_loss2 = tf.expand_dims(reco_HNR_loss2, 1, name=None)


            critic_loss = tf.math.reduce_mean((reco_MFCC_loss2 + reco_HNR_loss2)*mask / tf.reduce_sum(mask)) 

        critic_grad = tape.gradient(critic_loss, self.critic.model.trainable_variables)
        
        self.critic.opt.apply_gradients(
            zip(critic_grad, self.critic.model.trainable_variables)
        )
        del tape, critic_grad

        # Train actor
        with tf.GradientTape() as tape:
            initial_states=[state_hs, state_cs]
            [a_outs, a_excitation, lstm_state_out1, lstm_state_out2] = self.actor.model([state_sequences, state_arts, HNR_sequences,initial_states[0], initial_states[1]], training=True)

            #softargmax
            # alpha = 100 * a_excitation

            # alpha = tf.nn.softmax(alpha, axis = 2)
            # indices = tf.range(3, dtype=tf.float32)
            # indices_x = tf.reshape(indices, [-1, 1]) #28 * 1
            # outputs = tf.matmul(alpha, indices_x)
            # difference=outputs[1:]-outputs[:-1]
            # difference=tf.clip_by_value(difference,-1,1)

            # change_loss=tf.math.reduce_mean(tf.math.square(difference))
            change_loss=tf.constant(0)
            #a_excitation=tf.clip_by_value(a_excitation, 0, 2)
            #a_excitation=tf.math.round(a_excitation)
            #critic_in=np.concatenate([state, a_outs], axis=2)

            filledActions=actions
            if self.artParamN<9:
                for bat in tf.range(0,32):
                    for par in range(0,self.artParamN):
                      filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2]], [a_outs[bat,par*2]])
                      filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2+1]], [a_outs[bat,par*2+1]])
            else:
                filledActions=a_outs

            [reco_MFCC, reco_HNR, _] = self.critic.model([state_arts, a_excitation, filledActions, self.critic_lstm1_last_state_h, self.critic_lstm1_last_state_c, self.critic_lstm2_last_state_h, self.critic_lstm2_last_state_c], training=True)
            target_MFCC = state_sequences[:, inputLenFrames*self.lookBackN : inputLenFrames*self.lookBackN+self.evalFeatLen, :]
            weighted_sq_error = tf.square(target_MFCC - reco_MFCC) * self.MFCCweights
            current_actor_MFCC_loss = tf.math.reduce_mean(weighted_sq_error, axis=[1,2])
            target_HNR = HNR_sequences[:, inputLenFrames*self.lookBackN : inputLenFrames*self.lookBackN+self.evalFeatLen]
            current_HNR_loss = tf.math.reduce_mean(tf.math.square(target_HNR - reco_HNR[:,0:self.evalFeatLen]), axis=[1,2])
            # current_HNR_loss = current_HNR_loss*10

                            
            if self.CONTRASTIVE_LOSS and self.CONTRASTIVE_LOSS_WEIGHT>0:
                # Flatten and normalize
                reco_vecs = tf.reshape(reco_MFCC, [self.batch_size, -1])        # (B, T*F)
                target_vecs = tf.reshape(target_MFCC, [self.batch_size, -1])    # (B, T*F)
                reco_vecs = tf.math.l2_normalize(reco_vecs, axis=1)
                target_vecs = tf.math.l2_normalize(target_vecs, axis=1)

                # Similarity matrix
                logits = tf.matmul(reco_vecs, target_vecs, transpose_b=True)  # (B, B)
                temperature = 0.07
                logits /= temperature

                # Contrastive loss: InfoNCE
                labels = tf.range(self.batch_size)  # positive pairs are on diagonal
                contrastive_loss = tf.nn.softmax_cross_entropy_with_logits(
                    labels=tf.one_hot(labels, depth=self.batch_size),
                    logits=logits
                )

                actor_reco_loss = current_actor_MFCC_loss + current_HNR_loss + contrastive_loss * self.CONTRASTIVE_LOSS_WEIGHT

            else:
                actor_reco_loss = current_actor_MFCC_loss + current_HNR_loss

            actor_loss = actor_reco_loss
            if self.INVERT_SELF:
                [a_outs2, a_excitation2, invert_own_states_out1, invert_own_states_out2] = self.actor.model([synt_sequences, state_arts, synt_HNR_sequences, self.last_state_h, self.last_state_c], training=True)
                self.last_state_h.assign(invert_own_states_out1)
                self.last_state_c.assign(invert_own_states_out2)
                action_match_loss = tf.math.reduce_mean(tf.math.square(a_outs2 - actions),axis=[1])
                HNR_match_loss = tf.math.reduce_mean(tf.math.square(a_excitation2 - excitations),axis=[1,2])
                if self.ONLY_BABBLE:
                    actor_loss = action_match_loss*self.self_weight + HNR_match_loss*self.self_weight
                else:
                    actor_loss = actor_loss + action_match_loss*self.self_weight + HNR_match_loss*self.self_weight
            else:
                action_match_loss=tf.constant(0)
                HNR_match_loss=tf.constant(0)
                invert_own_states_out=tf.constant(0)

            actor_loss=(actor_loss)*mask / tf.reduce_sum(mask)
            actor_loss = tf.math.reduce_mean(actor_loss)


        self.critic_lstm1_last_state_h.assign(critic_states_out[0])
        self.critic_lstm1_last_state_c.assign(critic_states_out[1])
        self.critic_lstm2_last_state_h.assign(critic_states_out[2])
        self.critic_lstm2_last_state_c.assign(critic_states_out[3])

        grads = tape.gradient(actor_loss, self.actor.model.trainable_variables)
        self.actor.opt.apply_gradients(zip(grads, self.actor.model.trainable_variables))
        #print(grads)
        #input("Press Enter to continue...")
        round2_MFCC_loss=tf.constant(0)
        round2_HNR_loss=tf.constant(0)
        # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")
        del tape, grads

        #grads = tape.gradient()
        return reco_MFCC_loss2, reco_HNR_loss2, critic_loss, TD_loss, Q_current, actor_reco_loss, change_loss, actor_loss, current_HNR_loss, current_actor_MFCC_loss, round2_MFCC_loss, round2_HNR_loss, action_match_loss, HNR_match_loss
    
    @tf.function
    def learn_td(self, energies, synt_sequences, HNR_sequences, synt_HNR_sequences, state_sequences, state_arts, actions, next_actions, excitations, rewards, next_state_sequences, next_HNR_sequences, next_state_arts, terminals, state_hs, state_cs, next_state_hs, next_state_cs):


        # Train critic
        with tf.GradientTape() as tape:

            [target_actions, target_excitation, lstm_state_out1, lstm_state_out2] = self.target_actor.model([next_state_sequences, next_state_arts, next_HNR_sequences, next_state_hs, next_state_cs], training=True)

            filledActions=next_actions
            if self.artParamN<9:
                for bat in tf.range(0,32):
                    for par in range(0,self.artParamN):
                        filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2]], [target_actions[bat,par*2]])
                        filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2+1]], [target_actions[bat,par*2+1]])
            else:
                filledActions=target_actions

            [next_MFCC_out, next_HNR_out, next_Q_out, target_critic_states_out] = self.target_critic.model([next_state_arts, target_excitation, filledActions, next_state_sequences, next_HNR_sequences, self.target_critic_lstm1_last_state_h, self.target_critic_lstm1_last_state_c, self.target_critic_lstm2_last_state_h, self.target_critic_lstm2_last_state_c], training=True)

            weighted_sq_error = tf.square(synt_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:] - state_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]) * self.MFCCweights
            reco_MFCC_loss = tf.math.reduce_mean(weighted_sq_error, axis=[1,2])
            reco_MFCC_loss = tf.expand_dims(reco_MFCC_loss, 1, name=None)
            MFCC_reward = -reco_MFCC_loss
            
            # reco_MFCC_loss = tf.math.reduce_mean(tf.math.square(synt_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:] - state_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]), axis=[1,2])
            # reco_MFCC_loss = tf.expand_dims(reco_MFCC_loss, 1, name=None)
            # MFCC_reward = -reco_MFCC_loss
            # # print(reco_MFCC_loss)
            #
            reco_HNR_loss = tf.math.reduce_mean(tf.math.square(synt_HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:] - HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]), axis=[1,2])
            reco_HNR_loss = tf.expand_dims(reco_HNR_loss, 1, name=None)
            HNR_reward = -reco_HNR_loss
            # print(reco_HNR_loss)

            rewards=HNR_reward + MFCC_reward
            # print(Q_target)

            [reco_MFCC, reco_HNR, Q_current, critic_states_out] = self.critic.model([state_arts, excitations, actions, state_sequences, HNR_sequences, self.critic_lstm1_last_state_h, self.critic_lstm1_last_state_c, self.critic_lstm2_last_state_h, self.critic_lstm2_last_state_c], training=True)


            Q_target=rewards+self.gamma*tf.math.multiply(next_Q_out,(1-terminals))

            # input()
            TD_loss = tf.math.square(Q_target - Q_current)
            TD_loss = tf.squeeze(TD_loss, axis=1)

            self.target_critic_lstm1_last_state_h.assign(target_critic_states_out[0])
            self.target_critic_lstm1_last_state_c.assign(target_critic_states_out[1])
            self.target_critic_lstm2_last_state_h.assign(target_critic_states_out[2])
            self.target_critic_lstm2_last_state_c.assign(target_critic_states_out[3])

            # current_actor_MFCC_loss = tf.math.reduce_mean(tf.math.square(state_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+15,:] - reco_MFCC))
            # current_HNR_loss = tf.math.reduce_mean(tf.math.square(HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+15] - reco_HNR[:,0:15,0]))

            mask = tf.reduce_any(tf.not_equal(synt_sequences, 0), axis=[1, 2])  # True for non-zero sequences
            mask = tf.cast(mask, tf.float32)  # Convert to float for multiplication

            reco_MFCC_loss2 = tf.math.reduce_mean(tf.math.square(synt_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:] - reco_MFCC), axis=[1,2])
            # print(reco_MFCC_loss2)
            reco_HNR_loss2 = tf.math.reduce_mean(tf.math.square(synt_HNR_sequences[:,inputLenFrames*self.lookBackN:inputLenFrames*self.lookBackN+self.evalFeatLen,:]- reco_HNR), axis=[1,2])
            # reco_HNR_loss2 = tf.expand_dims(reco_HNR_loss2, 1, name=None)


            critic_loss = tf.math.reduce_mean(TD_loss*mask / tf.reduce_sum(mask))


        critic_grad = tape.gradient(critic_loss, self.critic.model.trainable_variables)
        
        self.critic.opt.apply_gradients(
            zip(critic_grad, self.critic.model.trainable_variables)
        )
        del tape, critic_grad

        # Train actor
        with tf.GradientTape() as tape:
            initial_states=[state_hs, state_cs]
            [a_outs, a_excitation, lstm_state_out1, lstm_state_out2] = self.actor.model([state_sequences, state_arts, HNR_sequences,initial_states[0], initial_states[1]], training=True)

            #softargmax
            # alpha = 100 * a_excitation

            # alpha = tf.nn.softmax(alpha, axis = 2)
            # indices = tf.range(3, dtype=tf.float32)
            # indices_x = tf.reshape(indices, [-1, 1]) #28 * 1
            # outputs = tf.matmul(alpha, indices_x)
            # difference=outputs[1:]-outputs[:-1]
            # difference=tf.clip_by_value(difference,-1,1)

            # change_loss=tf.math.reduce_mean(tf.math.square(difference))
            change_loss=tf.constant(0)
            #a_excitation=tf.clip_by_value(a_excitation, 0, 2)
            #a_excitation=tf.math.round(a_excitation)
            #critic_in=np.concatenate([state, a_outs], axis=2)

            filledActions=actions
            if self.artParamN<9:
                for bat in tf.range(0,32):
                    for par in range(0,self.artParamN):
                      filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2]], [a_outs[bat,par*2]])
                      filledActions = tf.tensor_scatter_nd_update(filledActions, [[bat, par*2+1]], [a_outs[bat,par*2+1]])
            else:
                filledActions=a_outs

            [reco_MFCC, reco_HNR, Q_out,_] = self.critic.model([state_arts, a_excitation, filledActions, state_sequences, HNR_sequences, self.critic_lstm1_last_state_h, self.critic_lstm1_last_state_c, self.critic_lstm2_last_state_h, self.critic_lstm2_last_state_c], training=True)
            current_actor_MFCC_loss = tf.constant(0) #not used
            current_HNR_loss = tf.constant(0) #not used
            actor_loss = tf.math.reduce_mean(-Q_out)
            actor_reco_loss=tf.constant(0)
            action_match_loss=tf.constant(0)
            HNR_match_loss=tf.constant(0)
            invert_own_states_out=tf.constant(0)

        self.critic_lstm1_last_state_h.assign(critic_states_out[0])
        self.critic_lstm1_last_state_c.assign(critic_states_out[1])
        self.critic_lstm2_last_state_h.assign(critic_states_out[2])
        self.critic_lstm2_last_state_c.assign(critic_states_out[3])

        grads = tape.gradient(actor_loss, self.actor.model.trainable_variables)
        self.actor.opt.apply_gradients(zip(grads, self.actor.model.trainable_variables))
        #print(grads)
        #input("Press Enter to continue...")
        round2_MFCC_loss=tf.constant(0)
        round2_HNR_loss=tf.constant(0)
        # print(f"Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")
        del tape, grads

        #grads = tape.gradient()
        return reco_MFCC_loss2, reco_HNR_loss2, critic_loss, TD_loss, Q_current, actor_reco_loss, change_loss, actor_loss, current_HNR_loss, current_actor_MFCC_loss, round2_MFCC_loss, round2_HNR_loss, action_match_loss, HNR_match_loss