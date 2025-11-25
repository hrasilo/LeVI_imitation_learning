import numpy as np
from config_15frame_noLB import inputLenFrames, orig_posit, tau, episodes
from helpFunctions2 import resetTube, scale_parameters_to_01_V1
# from featureFunctions import get_features_HNR01
from scipy.io.wavfile import write
import os, psutil

def test_imitation(agent, MFCCs_test, HNRs_test, Es_test, test_word_indices, TD_LEARNING, whitenData, PLOT, output_folder, artParamN, SQUEEZE_PLOTS, bigFig, axes_dict, get_features_function, initializer, MFCC_dims, CORPUS, lookBackN, inFramesN, artParameters_test=None, save_wavs=0, annotations=[]):


    firstWindow=lookBackN # If lookBack == 1 for example, can only start from frame 1
    HNR_all_out_vs_in_errors_test_per_word=[]
    E_all_out_vs_in_errors_test_per_word=[]
    HNR_all_critic_vs_in_errors_test_per_word=[]
    HNR_all_critic_vs_out_errors_test_per_word=[]
    all_MFCC_out_vs_in_errors_per_word=[]
    all_parameter_errors_per_word=[]
    all_MFCC_out_vs_in_errors_per_word_per_frame=[]
    HNR_all_out_vs_in_errors_test_per_word_per_frame=[]

    print('Testing %s test set words' % test_word_indices[:-1])
    for word in test_word_indices:
        # print('Testing word %s' % word)
        # word=random.randint(0, len(MFCCs_test)-1)
        utterance_MFCCs=MFCCs_test[word]
        utterance_HNRs=HNRs_test[word]
        utterance_Es=Es_test[word]

        targetPosit=np.zeros((9,5))
        targetTime=np.zeros((9,5))

        if CORPUS=="LeVI":
            trueParameters=artParameters_test[word]
            targets=trueParameters[14::15]
            targets=scale_parameters_to_01_V1(targets)
            times=np.ones([targets.shape[0],9])*5/20
            conc = np.empty([targets.shape[0], 18])
            conc[:,0::2] = targets
            conc[:,1::2] = times
            targets2tile=np.tile(conc,(2,1))

        lastWindow=int(np.floor(utterance_MFCCs.shape[0]/inputLenFrames))-inFramesN
        # print("last window is %s",lastWindow)
        orig_posit2=scale_parameters_to_01_V1(orig_posit, direction=1)
        orig_posit2=orig_posit2[np.newaxis,...]
        all_parameters=np.repeat(orig_posit2,lookBackN*inputLenFrames,axis=0)
        all_excitations=np.zeros((lookBackN*inputLenFrames,3))
        total_HNR_out=np.zeros((lookBackN*inputLenFrames,1))
        total_E_out=np.zeros((lookBackN*inputLenFrames,1))
        total_MFCC_out=np.zeros((lookBackN*inputLenFrames,agent.featureDim))
        critic_HNR_out=np.zeros((lookBackN*inputLenFrames,1))
        all_pitches=[]
        all_synt_samples=[]
        agent.reset()
        all_synt_samples=[]
        if lastWindow>2:

            for i in range(firstWindow,lastWindow):
                start=i*inputLenFrames
                if i==firstWindow:
                    agent.reset_states()
                    agent.sequence_start=1
                    agent.actor.model.reset_states()
                    agent.critic.model.reset_states()
                else:
                    agent.sequence_start=0

                MFCCin = utterance_MFCCs[start-inputLenFrames*lookBackN:start+inputLenFrames*(inFramesN-lookBackN),:]
                HNRin = utterance_HNRs[start-inputLenFrames*lookBackN:start+inputLenFrames*(inFramesN-lookBackN)]
                Ein = utterance_Es[start-inputLenFrames*lookBackN:start+inputLenFrames*(inFramesN-lookBackN)]
                HNRin=HNRin[..., np.newaxis]
                Ein=Ein[..., np.newaxis]

                action, excitation = agent.choose_action(MFCCin, HNRin, episodeN=None, use_noise=0)
                
                if CORPUS=="LeVI":
                    filledAction = np.reshape(targets2tile[i,:],(1,18))  
                    for par in range(0,artParamN):
                        filledAction[0,par*2]=action[0,par*2]
                        filledAction[0,par*2+1]=action[0,par*2+1]
                else:
                    filledAction = action

                # print("Time while filling is  %s" % (time.process_time()-starti))
                # starti = time.process_time()
                synt_samples, parameters, buf_index, pitchTrajectory  = agent.act(filledAction, excitation, fill_buffer=0)

                # print("Time while choosing is %s" % (time.process_time()-starti))
                # starti = time.process_time()
                # from matplotlib import pyplot as plt
                # f,a = plt.subplots(1,1)
                # a.plot(excitation)
                MFCCin=MFCCin[np.newaxis, ...]
                HNRin=HNRin[np.newaxis, ...]


                all_pitches.append(pitchTrajectory)
                all_parameters=np.append(all_parameters,parameters,axis=0)
                all_excitations=np.append(all_excitations,excitation,axis=0)
                excitation2=excitation[np.newaxis, ...]

                # targetTime = np.delete(targetTime,1,axis=0)
                # targetTime = np.delete(targetTime,2,axis=0)
                # targetVec = np.concatenate((targetPosit.flatten(), targetTime.flatten()/25))
                # targetVec = [None, targetVec]

                # starti = time.process_time()
                if TD_LEARNING:
                    [critic_value, HNR_out, Q_out] = agent.predict_critic([agent.stateArt, excitation2, filledAction, MFCCin[:,0:inputLenFrames*inFramesN,:], HNRin[:,0:inputLenFrames*inFramesN],agent.critic_lstm1_last_state_h_1, agent.critic_lstm1_last_state_c_1, agent.critic_lstm2_last_state_h_1, agent.critic_lstm2_last_state_c_1], TD_LEARNING)
                else:
                    [critic_value, HNR_out, critic_initial_states] = agent.predict_critic([agent.stateArt, excitation2, filledAction, agent.critic_lstm1_last_state_h_1, agent.critic_lstm1_last_state_c_1, agent.critic_lstm2_last_state_h_1, agent.critic_lstm2_last_state_c_1], TD_LEARNING)



                # print("Time while running through critic %s" % (time.process_time()-starti))
                all_synt_samples.append(synt_samples)
                critic_HNR_out=np.append(critic_HNR_out, HNR_out.numpy()[0],axis=0)


                # from matplotlib import pyplot as plt
                # # if not plt.fignum_exists(10):
                # sampleFig, sampleAxes = plt.subplots(1, 1, num=15)
                # sampleAxes.plot(np.squeeze(synt_samples))
                # sampleFig.canvas.draw()
                # sampleFig.canvas.flush_events()
                # plt.show()

      


            all_synt_samples=np.concatenate(all_synt_samples, axis=1)
            all_synt_samples = all_synt_samples / np.max(np.abs(all_synt_samples))
            all_pitches=np.concatenate(all_pitches, axis=1)
            full_MFCC, full_HNR, full_E = get_features_function(all_synt_samples, all_pitches, whitenData, MFCC_dims)
            Energy_scaled=(full_E-min(full_E))/(max(full_E)-min(full_E))
            full_HNR=full_HNR[..., np.newaxis]
            full_E=Energy_scaled[..., np.newaxis]

            total_MFCC_out=np.append(total_MFCC_out, full_MFCC, axis=0)
            total_HNR_out=np.append(total_HNR_out, full_HNR, axis=0)
            total_E_out=np.append(total_E_out, full_E, axis=0)

            all_critic_HNR_out=np.squeeze(critic_HNR_out)
            all_HNR_out=np.squeeze(total_HNR_out)
            all_E_out=np.squeeze(total_E_out)
            all_critic_HNR_out=np.squeeze(np.concatenate(critic_HNR_out, axis=0))

            # all_excitations=np.concatenate(all_excitations, axis=0)
            compareRange=slice(50,50+15*7)
            featureCompareRange=slice(firstWindow*inputLenFrames,all_HNR_out.shape[0])
            if CORPUS=="LeVI":
                cmp=trueParameters[compareRange,:]
                parameter_error=np.square(scale_parameters_to_01_V1(all_parameters[compareRange,:])-scale_parameters_to_01_V1(cmp)).mean(axis=(0,1))
            else:
                parameter_error=0
                # parameter_error_per_frame = (scale_parameters_to_01_V1(all_parameters[compareRange,:])-scale_parameters_to_01_V1(cmp))**2
            # if PLOT and word==0:
            if PLOT and word==0:
                
                from matplotlib import pyplot as plt
                # if not plt.fignum_exists(10):
                

                axes_dict["parAxes"].cla()
                # axes_dict["parAxes"].plot(all_parameters,'r')
                sc=scale_parameters_to_01_V1(all_parameters)
                for c in range(0,9):
                    axes_dict["parAxes"].plot(sc[:,c]+c,'r')
                if CORPUS=="LeVI":
                    axes_dict["parAxes"].plot(trueParameters,'b--')
                axes_dict["exiAxes"].cla()
                axes_dict["exiAxes"].plot(np.argmax(all_excitations,axis=1).astype(np.int16))

                axes_dict["HNRAxes"].cla()
                axes_dict["HNRAxes"].plot(all_HNR_out)
                axes_dict["HNRAxes"].plot(utterance_HNRs,'r')
                axes_dict["HNRAxes"].plot(all_critic_HNR_out,'k')

                axes_dict["MFCCLossAxes"].plot(total_MFCC_out[:,0],'b')
                axes_dict["MFCCLossAxes"].plot(utterance_MFCCs[:,0],'r')



                if not SQUEEZE_PLOTS:
                    HNRFig.canvas.draw()
                    parFig.canvas.draw()
                    parFig.canvas.flush_events()
                    exiFig.canvas.draw()
                    exiFig.canvas.flush_events()
                    HNRFig.canvas.flush_events()
                else:
                    bigFig.canvas.flush_events()
                    bigFig.canvas.draw()



                ER=np.square(total_MFCC_out[featureCompareRange,:] - utterance_MFCCs[featureCompareRange,:])

                MFCCerrorFig, MFCCerrorAxes = plt.subplots(2, num=13)
                # MFCCerrorAxes[0].plot(np.mean(ER,axis=0))
                # MFCCerrorAxes[1].plot(np.mean(ER,axis=1))
                # plot only MFCC coefficients 0, 1 and 5
                for c in (0, 1, 5):
                    MFCCerrorAxes[0].plot(total_MFCC_out[featureCompareRange, c], label=f'out coeff {c}')
                MFCCerrorAxes[0].legend()
                for c in (0, 1, 5):
                    MFCCerrorAxes[1].plot(utterance_MFCCs[featureCompareRange, c], label=f'utt coeff {c}')
                MFCCerrorAxes[1].legend()
                MFCCerrorFig.canvas.draw()
                MFCCerrorFig.canvas.flush_events()
                # plt.savefig("MFCC_errors_TD"+str(TD_LEARNING)+".pdf")


            if save_wavs:
                all_synt_samples=np.squeeze(all_synt_samples)
                audio = all_synt_samples * (2**15 - 1) / np.max(np.abs(all_synt_samples))
                # Convert to 16-bit data
                audio = audio.astype(np.int16)
                write(("%s/imitation_word_%s_%s.wav" % (output_folder, word, annotations[word])), 16000, audio)



            HNR_all_out_vs_in_errors_test_per_word.append(np.square(all_HNR_out[featureCompareRange] - utterance_HNRs[featureCompareRange]).mean(axis=0))
            E_all_out_vs_in_errors_test_per_word.append(np.square(all_E_out[featureCompareRange] - utterance_Es[featureCompareRange]).mean(axis=0))
            HNR_all_critic_vs_in_errors_test_per_word.append(np.square(all_critic_HNR_out[featureCompareRange] - utterance_HNRs[featureCompareRange]).mean(axis=0))
            HNR_all_critic_vs_out_errors_test_per_word.append(np.square(all_critic_HNR_out[featureCompareRange] - all_HNR_out[featureCompareRange]).mean(axis=0))
            all_MFCC_out_vs_in_errors_per_word.append(np.mean(np.square(total_MFCC_out[featureCompareRange,:] - utterance_MFCCs[featureCompareRange,:])))
            # all_MFCC_out_vs_in_errors_per_word_per_frame.append(np.square(total_MFCC_out[featureCompareRange,:] - utterance_MFCCs[featureCompareRange,:]))
            # HNR_all_out_vs_in_errors_test_per_word_per_frame.append(np.square(all_HNR_out[featureCompareRange] - utterance_HNRs[featureCompareRange]))
            all_parameter_errors_per_word.append(parameter_error)
            # print(f"Test Memory usage (MB): {psutil.Process(os.getpid()).memory_info().rss / 1024**2:.2f}")

    return HNR_all_out_vs_in_errors_test_per_word, HNR_all_critic_vs_in_errors_test_per_word, HNR_all_critic_vs_out_errors_test_per_word, E_all_out_vs_in_errors_test_per_word, all_MFCC_out_vs_in_errors_per_word, all_parameter_errors_per_word, all_MFCC_out_vs_in_errors_per_word_per_frame, HNR_all_out_vs_in_errors_test_per_word_per_frame
