function [fig, accuracy, precisionAvg, recallAvg, specificityAvg, f1Avg, precision, recall, specificity, f1, AUC] = visualizeModelOutput(dlvideo, dltruth, dlpred)
    labels = ["Reg Intubate", "Left Intubate", ...
              "Right Intubate", "Esoph Intubate"];
    numClasses = size(labels,1);

    % Extract and convert dlarray data
    video = gather(extractdata(dlvideo));
    truth = gather(extractdata(dltruth));
    pred  = gather(extractdata(dlpred));

    % Remove singleton batch dimension:
    % Video: H x W x C x T
    % Classification: C x T
    video = squeeze(video);
    truth = squeeze(truth);
    pred = squeeze(pred);

    %% Convert one-hot/probabilities to class labels
    [~, predClass]  = max(pred,  [], 1);
    [~, truthClass] = max(truth, [], 1);

    predClass  = predClass(:);
    truthClass = truthClass(:);

    predLabel  = labels(predClass);
    truthLabel = labels(truthClass);

    %% Accuracy
    accuracy = sum(predClass == truthClass) / numel(truthClass);

    %% Make pred/truth visualizer

    numFrames  = size(video,4);
    numClasses = size(truth,1);

    % Create figure and layout
    fig = figure('Name', "Model Output Visualizer", ...
        'Color', 'w', 'NumberTitle', 'off');

    tl = tiledlayout(fig, 2, 2, ...
        'TileSpacing', 'compact', 'Padding', 'compact');

    % Video (top)
    ax1 = nexttile(tl);
    C = confusionmat(truthClass,predClass);
    cm = confusionchart(C, labels);
    cm.Normalization = "absolute";
    cm.Normalization = "row-normalized";
    cm.RowSummary = "row-normalized";
    cm.ColumnSummary = "column-normalized";
    sortClasses(cm,'descending-diagonal')
    cm.RowSummary = "off";
    cm.ColumnSummary = "off";
    title(ax1, sprintf('Confusion Matrix, Accuracy: %d',accuracy));
    % hImg1 = imagesc(ax1, video(:,:,1,1));
    % axis(ax1, 'image');
    % axis(ax1, 'off');
    % colormap(ax1, "default");
    % title(ax1, sprintf('td-EIT Video: Frame 1/%d [top]', ...
    %     numFrames));

    % Ground truth
    ax2 = nexttile(tl);
    imagesc(ax2, 1:numFrames, 1:numClasses, truth);
    axis(ax2, 'tight');
    set(ax2, 'YTick', 1:numClasses, 'YTickLabel', labels);
    ylabel(ax2, 'Class');
    xlabel(ax2, 'Frame');
    title(ax2, 'Ground-truth');
    c1 = colorbar(ax2, Ticks=[0 0.5 1]);
    c1.Label.String = 'P[Class]';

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

    % Video (bottom)
    ax4 = nexttile(tl);
    hold(ax4, 'on');
    AUC = zeros(numClasses,1);

    for k = 1:numClasses
        % One-vs-rest labels
        yTrue = truth(k,:)';

        % Predicted probability for class k
        yScore = pred(k,:)';

        [X,Y,~,AUC(k)] = perfcurve(yTrue,yScore,1);

        plot(ax4, X,Y,'LineWidth',2,...
            'DisplayName',sprintf('%s (AUC = %.3f)',...
            labels(k),AUC(k)));
    end

    plot(ax4, [0 1],[0 1],'k--','DisplayName','Random Classifier');
    xlabel(ax4,'False Positive Rate');
    ylabel(ax4,'True Positive Rate');
    title(ax4,'ROC Curves');
    legend(ax4,'Location','southeast');
    grid(ax4, 'on');
    xlim(ax4, [0 1]);
    ylim(ax4, [0 1]);
    axis(ax4, 'square');
    
    hold(ax4, 'off');
    % hImg2 = imagesc(ax4, video(:,:,2,1));
    % axis(ax4, 'image');
    % axis(ax4, 'off');
    % colormap(ax4, "default");
    % title(ax4, "[bottom]");

    % Predictions
    ax3 = nexttile(tl);
    imagesc(ax3, 1:numFrames, 1:numClasses, pred);
    axis(ax3, 'tight');
    set(ax3, 'YTick', 1:numClasses, 'YTickLabel', labels);
    ylabel(ax3, 'Class');
    xlabel(ax3, 'Frame');
    title(ax3, 'Model prediction');
    c2 = colorbar(ax3);
    c2.Label.String = 'P[Class]';

    title(tl, 'Model Performance')

    % Frame cursors
    % hold(ax2, 'on');
    % gtCursor = xline(ax2, 1, 'w', 'LineWidth', 1.5);
    % hold(ax2, 'off');
    % 
    % hold(ax3, 'on');
    % predCursor = xline(ax3, 1, 'w', 'LineWidth', 1.5);
    % hold(ax3, 'off');

    %Slider for video frame navigation
    % slider = uicontrol(fig, 'Style', 'slider', ...
    %    'Units', 'normalized', ...
    %    'Position', [0.25 0.015 0.5 0.035], ...
    %    'Min', 1, 'Max', numFrames, 'Value', 1, ...
    %    'SliderStep', [1/max(numFrames-1,1), ...
    %                   min(10/max(numFrames-1,1),1)]);
    % 
    % slider.Callback = @(src,~) updateFrame(round(src.Value));
    % fig.KeyPressFcn = @keyPress;

    % function updateFrame(t)
    %     t = max(1, min(numFrames, t));
    %     % slider.Value = t;
    %     hImg1.CData = video(:,:,1,t);
    %     hImg2.CData = video(:,:,2,t);
    % 
    %     title(ax1, sprintf('td-EIT Video: Frame 1/%d [top]', ...
    %         numFrames));
    % 
    %     gtCursor.Value = t;
    %     predCursor.Value = t;
    %     drawnow limitrate;
    % end

    % function keyPress(~, event)
    %     switch event.Key
    %         case 'rightarrow'
    %             updateFrame(round(slider.Value) + 1);
    %         case 'leftarrow'
    %             updateFrame(round(slider.Value) - 1);
    %     end
    % end
end
