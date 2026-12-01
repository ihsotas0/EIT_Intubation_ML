clear
clc
close all

%% Extract underlying data
% load best_result.mat
% dltruth    = dltruth(:,:,2:end);
labels     = ["Regular Intubate"; "Left Intubate"; "Right Intubate"; "Esoph Intubate"];
numClasses = size(labels,1);

pred  = squeeze(extractdata(dlpred));
truth = squeeze(extractdata(dltruth));

%% Convert one-hot/probabilities to class labels
[~, predClass]  = max(pred,  [], 1);
[~, truthClass] = max(truth, [], 1);

predClass  = predClass(:);
truthClass = truthClass(:);

predLabel  = labels(predClass);
truthLabel = labels(truthClass);

%% Accuracy
accuracy = sum(predClass == truthClass) / numel(truthClass)

%% Confusion Matrix

C = confusionmat(truthClass,predClass);

figure
    cm = confusionchart(C, labels);
    cm.Normalization = "absolute";
    cm.Normalization = "row-normalized";
    cm.RowSummary = "row-normalized";
    cm.ColumnSummary = "column-normalized";
    sortClasses(cm,'descending-diagonal')
    cm.RowSummary = "off";
    cm.ColumnSummary = "off";
    title('Confusion Matrix')

%% Class-wise metrics
precision   = zeros(numClasses,1);
recall      = zeros(numClasses,1);
specificity = zeros(numClasses,1);
f1          = zeros(numClasses,1);

for k = 1:numClasses
    % Find the TP/TN/FP/FN rate from the confusion matrix
    TP = C(k,k);
    FP = sum(C(:,k)) - TP;
    FN = sum(C(k,:)) - TP;
    TN = sum(C(:)) - TP - FP - FN;

    precision(k) = TP/(TP+FP);
    recall(k)    = TP/(TP+FN);          % sensitivity
    specificity(k) = TN/(TN+FP);

    f1(k) = 2*(precision(k)*recall(k)) / (precision(k)+recall(k));
end

% Protect against divide-by-zero
precision(isnan(precision))     = 0;
recall(isnan(recall))           = 0;
specificity(isnan(specificity)) = 0;
f1(isnan(f1))                   = 0;

%% Macro averages
precisionAvg   = mean(precision);
recallAvg      = mean(recall);
specificityAvg = mean(specificity);
f1Avg          = mean(f1);

%% ROC and AUC
figure;
hold on;

AUC = zeros(numClasses,1);

for k = 1:numClasses
    % One-vs-rest labels
    yTrue = truth(k,:)';

    % Predicted probability for class k
    yScore = pred(k,:)';

    [X,Y,~,AUC(k)] = perfcurve(yTrue,yScore,1);

    plot(X,Y,'LineWidth',2,...
        'DisplayName',sprintf('%s (AUC = %.3f)',...
        labels(k),AUC(k)));
end

plot([0 1],[0 1],'k--','DisplayName','Random Classifier');
    xlabel('False Positive Rate');
    ylabel('True Positive Rate');
    title('ROC Curves');
    legend('Location','southeast');
    grid on;
    axis square;

%% Print metrics

fprintf('\n=============================\n');
fprintf('Classification Results\n');
fprintf('=============================\n\n');

fprintf('Accuracy        : %.4f\n',accuracy);
fprintf('Avg Precision   : %.4f\n',precisionAvg);
fprintf('Avg Recall      : %.4f\n',recallAvg);
fprintf('Avg Specificity : %.4f\n',specificityAvg);
fprintf('Avg F1-score    : %.4f\n\n',f1Avg);

fprintf('Per-Class Metrics\n');
fprintf('-------------------------------------------------------------\n');
fprintf('% 16s | Precision | Recall | Specificity | F1\n', "Class");
fprintf('-------------------------------------------------------------\n');

for k = 1:numClasses
    fprintf('% 16s | %9.4f | %6.4f | % 11.4f | %6.4f\n',...
        labels(k),...
        precision(k),...
        recall(k),...
        specificity(k),...
        f1(k));
end

fprintf('\nAUC Values\n');
fprintf('-----------------------------\n');

for k = 1:numClasses
    fprintf('% 16s AUC = %.4f\n',labels(k),AUC(k));
end

fprintf('% 16s AUC = %.4f\n',"Mean", mean(AUC));