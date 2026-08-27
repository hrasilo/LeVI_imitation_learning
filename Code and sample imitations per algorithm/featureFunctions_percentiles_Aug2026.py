import parselmouth
from parselmouth.praat import call
import scipy.io as sio
import numpy as np
def get_HNR_using_pitch(all_synt_samples, pitches, minPitch=20):
        HNR_len=int(0.05*16000)
        pitches=np.squeeze(pitches)
        
        maxLag=np.round(1/minPitch*16000).astype(int)
        maxPitchIndex=np.floor((len(all_synt_samples[0])-HNR_len-maxLag)/(0.01*16000)).astype(int)
        ratio=np.zeros(maxPitchIndex)
        for i in range(0,maxPitchIndex):
            pitch=pitches[i]
            lag=np.round(1/pitch*16000).astype(int)
            start=np.round(i*0.01*16000).astype(int)
            
            samples=all_synt_samples[0,start:start+HNR_len+lag]
            s0=samples[0:HNR_len];
            s0=s0/np.sqrt(np.sum(s0**2))
            # rx0=np.sum(s0*s0)
            rx0=1   # Powers of both windows are normalized, AC at lag 0 becomes 1
            slag=samples[lag:lag+HNR_len]
            slag=slag/np.sqrt(np.sum(slag**2))
            rxt=np.sum(s0*slag)
            rx=rxt/rx0
            if rxt<0.01:
                ratio[i]=0 #Silence
            else:
                ratio[i]=rx/(1-rx);

        HNR=10*np.log10(np.maximum(ratio,0.0000001))
        HNR[HNR<-10]=-10

        return HNR
            # end

def scale_HNR_using_percentiles(HNR, whitenData):
    HNR=(HNR-whitenData.LeVI_HNR_low_percentile)/(whitenData.LeVI_HNR_high_percentile - whitenData.LeVI_HNR_low_percentile)
    # HNR = np.clip(HNR, 0, None)
    return HNR

def get_features_HNR01(all_synt_samples, pitchTrajectory, whitenData, MFCC_dims):
    beg=0



    sound = parselmouth.Sound(all_synt_samples,16000) # read the sound
    # start = time.process_time()
    # HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.1, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    synt_MFCC=synt_MFCC[:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
    synt_MFCC=synt_MFCC/whitenData.MFCC_SD[MFCC_dims]
    # HNR=np.transpose(HNR.values[:,:])
    # HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    HNR=get_HNR_using_pitch(all_synt_samples, pitchTrajectory)
    # print("own HNR time %s" % (time.process_time() - start))

    HNR=scale_HNR_using_percentiles(HNR, whitenData)
    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()

    # HNR=(HNR+10)/95

    

    return synt_MFCC, HNR, Energy

def get_features_raw(all_synt_samples, pitchTrajectory):
    beg=0



    sound = parselmouth.Sound(all_synt_samples,16000) # read the sound
    # start = time.process_time()
    # HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.1, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    # HNR=np.transpose(HNR.values[:,:])
    # HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    HNR=get_HNR_using_pitch(all_synt_samples, pitchTrajectory)
    # print("own HNR time %s" % (time.process_time() - start))

    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()

    HNR=(HNR+10)/95

    

    return synt_MFCC, HNR, Energy

def get_features_HNR_IQR(all_synt_samples, pitchTrajectory, whitenData):
    beg=0



    sound = parselmouth.Sound(all_synt_samples,16000) # read the sound
    # start = time.process_time()
    # HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.1, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    synt_MFCC=synt_MFCC[:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
    synt_MFCC=synt_MFCC/whitenData.MFCC_SD[MFCC_dims]
    # HNR=np.transpose(HNR.values[:,:])
    # HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    HNR=get_HNR_using_pitch(all_synt_samples, pitchTrajectory)
    # print("own HNR time %s" % (time.process_time() - start))

    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()

    #calculated in Matlab from LEVI's babble from sections where HNR is over -10dB
    # median = 8.53
    # IQR = 6.22
    HNR=(HNR-8.53)/6.22
    # min of LeVI= (-10-8.53)/6.22 = -2.9791
    # min of Azure = -2.4376
    #After scaling, clipped minimums don't mach
    # clipping LeVI to the azure min scaled value, corresponds to setting values under -6.6 dB of HNR to -10 dB HNR
    HNR=np.clip(HNR, -2.4376, None)
    

    return synt_MFCC, HNR, Energy

def get_features_HNR_IQR_noPitch(filename, whitenData):
    beg=0



    sound = parselmouth.Sound(filename) # read the sound
    # start = time.process_time()
    HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.01, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    synt_MFCC=synt_MFCC[:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
    synt_MFCC=synt_MFCC/whitenData.MFCC_SD[MFCC_dims]
    HNR=np.transpose(HNR.values[:,:])
    HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    # print("own HNR time %s" % (time.process_time() - start))

    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()
    #calculated in Matlab from LEVI's babble from sections where HNR is over -10dB
    # median = 8.53
    # IQR = 6.22
    HNR=(HNR-8.53)/6.22
    # min of LeVI= (-10-8.53)/6.22 = -2.9791
    # min of Azure = -2.4376
    #After scaling, clipped minimums don't mach
    # clipping LeVI to the azure min scaled value, corresponds to setting values under -6.6 dB of HNR to -10 dB HNR
    HNR=np.clip(HNR, -2.4376, None)

    

    return synt_MFCC, HNR, Energy

def get_features_HNR01_noPitch(filename, whitenData):
    beg=0



    sound = parselmouth.Sound(filename) # read the sound
    # start = time.process_time()
    HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.01, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    synt_MFCC=synt_MFCC[:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
    synt_MFCC=synt_MFCC/whitenData.MFCC_SD[MFCC_dims]
    HNR=np.transpose(HNR.values[:,:])
    HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    # print("own HNR time %s" % (time.process_time() - start))

    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()

    HNR=(HNR+10)/95

    

    return synt_MFCC, HNR, Energy

def get_features(all_synt_samples, pitchTrajectory, whitenData):
    beg=0



    sound = parselmouth.Sound(all_synt_samples,16000) # read the sound
    # start = time.process_time()
    # HNR = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.1, 4.5)
    # print("PÅraat HNR time %s" % (time.process_time() - start))
    mfcc_object = sound.to_mfcc(12,0.025/2,0.01)
    synt_MFCC=mfcc_object.to_array()
    # print(synt_MFCC.shape)
    synt_MFCC=np.transpose(synt_MFCC)
    # print(synt_MFCC.shape)
    # print("MFCCs")
    # input()

    Energy=synt_MFCC[:,0]

    synt_MFCC=synt_MFCC[:,MFCC_dims]-whitenData.MFCC_mean[MFCC_dims]
    synt_MFCC=synt_MFCC/whitenData.MFCC_SD[MFCC_dims]
    # HNR=np.transpose(HNR.values[:,:])
    # HNR=np.clip(HNR,-10,None)
    # print(HNR)
    # print(HNR_mean)
    # start = time.process_time()
    HNR=get_HNR_using_pitch(all_synt_samples, pitchTrajectory)
    # print("own HNR time %s" % (time.process_time() - start))

    # HNRtestAxes.cla()
    # HNRtestAxes.plot(HNR)
    # HNRtestAxes.plot(HNR2)
    
    # HNRtestFig.canvas.draw()
    # HNRtestFig.canvas.flush_events()
    # plt.show()
    HNR=HNR-whitenData.HNR_mean
    HNR=HNR/whitenData.HNR_SD

    # HNR=(HNR+10)/95
    # HNR=HNR/whitenData.HNR_SD

    

    return synt_MFCC, HNR, Energy