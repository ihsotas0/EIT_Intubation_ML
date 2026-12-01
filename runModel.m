function [dlvideo, dltruth, dlpred, fig, accuracy, precisionAvg, recallAvg, specificityAvg, f1Avg, precision, recall, specificity, f1, AUC] = runModel(model, abs_top, abs_bot, refFrameIdx,labels)
% NaN -> 0
abs_top(isnan(abs_top)) = 0;
abs_bot(isnan(abs_bot)) = 0;

% Dimensions: SSTS (height-width-time-depth)
video = cat(4, abs_top, abs_bot);

% Save reference frame and delete from video
refFrame = video(:,:,refFrameIdx,:);
video(:,:,refFrameIdx,:)=[];

%refFrame = abs_bot(:,:,refFrameIdx);
%abs_bot(:,:,refFrameIdx)=[];

% td-EIT: Subtract the first frame from the rest, return the remaining frames
video = video(:,:,:,:)-refFrame;
%video = abs_bot(:,:,:)-refFrame;

dlvideo = dlarray(video, "SSTSBC");
%dlvideo = dlarray(video, "SSTBC");

dlpred = model.predict(dlvideo);

% Make CT one-hot output

% Delete reference frame from labels array
labels(refFrameIdx) = [];

labelKey = ["Reg Intubate", "Left Lung Intubate", "Right Lung Intubate", "Esoph Intubate"];
truth = zeros(4,size(labels,1));

for i=1:size(labels,1)
        truth(labelKey==labels(i),i) = 1;
end

dltruth = dlarray(truth,"CTB");

[fig, accuracy, precisionAvg, recallAvg, specificityAvg, f1Avg, precision, recall, specificity, f1, AUC] = visualizeModelOutput(dlvideo, dltruth, dlpred);

end