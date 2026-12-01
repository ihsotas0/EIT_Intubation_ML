function angleVisualization(abs_top)

nFrames = size(abs_top, 3);

fig = figure('Name', 'Angle Visualization');
t = tiledlayout(fig, 2, 3);

ax = gobjects(6,1);
for k = 1:6
    ax(k) = nexttile(t);
end

s = uicontrol(fig, 'Style', 'slider', ...
    'Min', 1, 'Max', nFrames, ...
    'Value', 1, ...
    'SliderStep', [1/(nFrames-1), min(5/(nFrames-1),1)], ...
    'Units', 'normalized', ...
    'Position', [0.2 0.01 0.6 0.04]);

lbl = uicontrol(fig, 'Style', 'text', ...
    'Units', 'normalized', ...
    'Position', [0.42 0.055 0.16 0.04], ...
    'String', 'Frame: 1');

s.Callback = @(src,~) updateFrame(round(src.Value));

updateFrame(1);

    function updateFrame(frame)

        lbl.String = sprintf('Frame: %d', frame);

        for k = 1:6
            imagesc(ax(k), imrotate(abs_top(:,:,frame), (k-1), 'bicubic'));
            axis(ax(k), 'image');
            title(ax(k), sprintf('%d degrees', (k-1)));
        end

    end
end