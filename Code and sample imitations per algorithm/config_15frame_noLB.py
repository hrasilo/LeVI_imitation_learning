import numpy as np

N_param=9
SEED = 0
evalFeatLen=15
lookBackN=0 #1 uses 1 frame to the past, when trying to imitate the current frame
firstWindow=0 #First window of input features to be imitated, if 1, frame 0 can be fed as the look-back-frame
featureDim=12
inputLen = 0.15; #secondsMFCC
inputLenFrames = round(inputLen/0.01);
orig_posit=np.array([0.2647317158474316, 0.549474893967149, 0.849515970854184, 0.07465318367566634, 0.6, 0, 0.01, 0.19999999999999984, 0]);
inFramesN=1
artParamNTot=9
tau = 0.01
artDim=9
timeVec=15
episodes=50000
MFCC_dims=slice(1,13)
DATADIV=2000
test_word_indices=range(0,50)
TEST_INTERVAL=2500
