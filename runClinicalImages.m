clear all; clc; clear; close all

%% Load models
load trained_models/diff_3d_cnn_lstm_seq_to_seq_726k.mat train_net
model_name = '726k_full_3d';

%% 2 CNN
load trained_models/diff_726k_3d_for_2_cnn_layers.mat train_net
model_name = '726k_3d_for_2_layers';

%% Gpool
load trained_models/diff_726k_3d_for_gpool.mat train_net
model_name = '726k_3d_for_gpool';

%% Full 2D
load trained_models/diff_726k_2d.mat train_net
model_name = '726k_2d';

%% Run
data_path = '/run/user/1000/gvfs/smb-share:server=ripoff.math.colostate.edu,share=eit/Programs/EIT_Intubation_ML/Testing_Images/Clinical_Tests/';
result_path = '/home/jonah/Documents/Projects/EIT_Intubation_ML/Testing_Results_Auto/Clinical_Tests/';

% Case case folders
case_list = {dir(data_path).name}';
case_list(1:2) = [];

%% Main script

for k=1:size(case_list, 1)
    c=case_list(k);
    casePath = fullfile(data_path, c{1});
    file_list = {dir(casePath).name}';
    mat_files = file_list(contains(file_list, '.mat'));
    for j=1:size(mat_files,1)
        mat_file = mat_files(j);
        frames_str = regexp(mat_file{1}, 'Frames_\d+_\d+', 'match', 'once');
        getAndSaveResults(c,casePath,mat_file{1},train_net,sprintf("%s_%s",model_name,lower(frames_str)), result_path)
    end
end

function getAndSaveResults(c, casePath, mat_file, train_net, model_name, result_path)
    load(fullfile(casePath, mat_file),'abs_top','abs_bot'); % abs_top, abs_bot, labels (labels only for piglet data)
    
    labels = repmat("Reg Intubate",size(abs_top,3),1);

    refFrameIdx = sscanf(regexp(mat_file, 'Ref_(\d+)', 'match', 'once'), 'Ref_%d');
    [dlvideo, dltruth, dlpred, fig, accuracy, precisionAvg, recallAvg, specificityAvg, f1Avg, precision, recall, specificity, f1, AUC] = runModel(train_net,real(abs_top),real(abs_bot),refFrameIdx,labels);
    
    % Lazy code
    caseResultPathPng = fullfile(result_path, c{1}, sprintf("%s_bot_ref_%d_result.png",model_name,refFrameIdx));
    caseResultPathMat = fullfile(result_path, c{1}, sprintf("%s_bot_ref_%d_result.mat",model_name,refFrameIdx));
    
    % Save stuff
    pause(1)
    exportapp(fig, caseResultPathPng)
    close(fig)
    save(caseResultPathMat,"dlvideo","dltruth","dlpred", "accuracy", ...
        "precisionAvg", "recallAvg", "specificityAvg", "f1Avg", "precision", "recall", "specificity", "f1", "AUC")
end