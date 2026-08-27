import numpy as np
import time
import scipy.io as sio
from myconstants import *

class WhitenData:
    def __init__(self, datadir, method):
        #method = 0, use LeVI babble data to whiten MFCC
        if method == 0:
            start=time.process_time()
            loaddata = sio.loadmat(('%s/LeVI_babble_loud_whitening.mat' % datadir),variable_names=['MFCC_mean_LeVI','MFCC_SD_LeVI','HNR_mean_LeVI', 'HNR_SD_LeVI'])
            MFCC_mean=loaddata['MFCC_mean_LeVI']
            self.MFCC_mean=MFCC_mean[0]
            MFCC_SD=loaddata['MFCC_SD_LeVI']
            self.MFCC_SD=MFCC_SD[0]
            
            HNR_mean=loaddata['HNR_mean_LeVI']
            self.HNR_mean=HNR_mean[0]
            HNR_SD=loaddata['HNR_SD_LeVI']
            self.HNR_SD=HNR_SD[0]

        #method = 1, use Bart spoken data to whiten MFCC
        if method == 1:
            start=time.process_time()
            loaddata = sio.loadmat(('%s/Bart_corpus_final_loud_whitened.mat' % datadir),variable_names=['MFCC_mean','MFCC_SD'])
            MFCC_mean=loaddata['MFCC_mean']
            self.MFCC_mean=MFCC_mean[0]
            MFCC_SD=loaddata['MFCC_SD']
            self.MFCC_SD=MFCC_SD[0]

        if method == 2: #Azure data
            start=time.process_time()
            loaddata = sio.loadmat(('%s/Azure_corpus_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat' % datadir),variable_names=['MFCC_mean','MFCC_SD'])
            MFCC_mean=loaddata['MFCC_mean']
            self.MFCC_mean=MFCC_mean[0]
            MFCC_SD=loaddata['MFCC_SD']
            self.MFCC_SD=MFCC_SD[0]

        if method == 3: #CG data
            start=time.process_time()
            loaddata = sio.loadmat(('%s/all_CG_Y2_UK_male_1_utterances_ampNorm_MFCCwhitened_HNRpercentiles_cut_skipMissing.mat' % datadir),variable_names=['MFCC_mean','MFCC_SD'])
            MFCC_mean=loaddata['MFCC_mean']
            self.MFCC_mean=MFCC_mean[0]
            MFCC_SD=loaddata['MFCC_SD']
            self.MFCC_SD=MFCC_SD[0]

        loaddata = sio.loadmat(('%s/LeVI_babble_loud_whitening_percentiles.mat' % datadir),variable_names=['HNR_LeVI_low5_percentile', 'HNR_LeVI_high5_percentile'])
        self.LeVI_HNR_low_percentile = loaddata['HNR_LeVI_low5_percentile'][0][0]
        self.LeVI_HNR_high_percentile = loaddata['HNR_LeVI_high5_percentile'][0][0]


        loaddata = sio.loadmat(('%s/velAcc_whitening_fullBank_oct2023.mat' % datadir),variable_names=['vel_mean', 'vel_SD', 'acc_mean','acc_SD'])
        self.velMean=loaddata['vel_mean'][0]
        self.velSD=loaddata['vel_SD'][0]
        self.accMean=loaddata['acc_mean'][0]
        self.accSD=loaddata['acc_SD'][0]
        
        print("Loading time passed %s" % (time.process_time() - start))


