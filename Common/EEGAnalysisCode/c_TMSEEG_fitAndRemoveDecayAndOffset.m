% filepath: /home/nga4004/gitRepos/RELAX/AARATEPPipeline/Common/EEGAnalysisCode/c_TMSEEG_fitAndRemoveDecayAndOffset.m
function [EEG, misc] = c_TMSEEG_fitAndRemoveDecayAndOffset(EEG, varargin)
    % c_TMSEEG_fitAndRemoveDecayAndOffset - Fit and remove exponential decay + offset from TMS-EEG epochs
    %
    % For each channel and trial, fits the model:
    %   y = a * (exp(-b*x) + c * (exp(-d*x) + e * exp(-f*x))) + k
    % to the post-artifact data, then subtracts the full fitted curve (decay + offset)
    % from the entire epoch.
    %
    % Inputs:
    %   EEG       - Epoched EEGLAB EEG structure (already epoched around TMS events)
    %   varargin  - Parameter-value pairs:
    %     'artifactTimespan'       - [start, end] in seconds of the TMS artifact (default: [-0.004, 0.012])
    %     'fitTimespan'            - [start, end] in seconds for fitting window
    %     'doPlot'                 - Whether to generate diagnostic plots (default: false)
    %     'aggTrimPercent'         - Trim percent for mean aggregation across trials (default: 20)
    %     'fitParams'              - Pre-computed fit parameters (optional)
    %
    % Outputs:
    %   EEG  - Epoched EEG with decay+offset removed
    %   misc - Struct with fit diagnostics per channel/trial
    
    p = inputParser();
    p.addParameter('artifactTimespan',            [-0.004, 0.012], @(x) isnumeric(x) && numel(x)==2);
    p.addParameter('fitTimespan',                 [],              @(x) isempty(x) || (isnumeric(x) && numel(x)==2));
    p.addParameter('doPlot',                      false,           @islogical);
    p.addParameter('expWin',                      0,               @isnumeric);
    p.addParameter('fitParams',                   [],              @(x) isempty(x) || isnumeric(x));
    p.addParameter('steadyStateLength',           1500,            @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.parse(varargin{:});
    s = p.Results;
    
    timesS = EEG.times / 1e3; % convert ms -> s, column not guaranteed
    
    numChans  = EEG.nbchan;
    numTrials = EEG.trials;
    numPnts   = EEG.pnts;
    
    % Build fit window
    if isempty(s.fitTimespan)
        fitStart = s.artifactTimespan(2);
        fitEnd   = timesS(end);
    else
        fitStart = s.fitTimespan(1);
        fitEnd   = s.fitTimespan(2);
    end
    
    fitMask      = timesS >= fitStart & timesS <= fitEnd;
    fitTimesS    = timesS(fitMask);      % times used for fitting
    allTimesS    = timesS;               % all epoch times (for subtraction)
    weights = 1./sqrt(fitTimesS(:));
    weights = weights/max(weights);
    
    assert(sum(fitMask) >= 4, ...
        'c_TMSEEG_fitAndRemoveDecayAndOffset: fewer than 4 samples in fit window.');
    
    % Initialise outputs
    misc.fitParams        = nan(numChans, numTrials, 7);
    misc.fitGOF           = cell(numChans, numTrials);
    misc.fitFailed        = false(numChans, numTrials);

    % Bounds / start for full model (a, c, e are now independent amplitudes, k is pre-computed)
    lowerBounds = [-Inf, 100, -Inf,  30, -Inf, 0.1];
    upperBounds = [ Inf, 300,  Inf, 100,  Inf,  30];
    startPoint  = [   0, 175,    0,  75,    0,   5];

    eegData = double(EEG.data); % [chans x pnts x trials]
    eegDataOut = zeros(size(eegData)); 

    providedParams = s.fitParams;
    if ~isempty(providedParams)
        assert(isequal(size(providedParams), [numChans, numTrials, 7]), ...
            'c_TMSEEG_fitAndRemoveDecayAndOffset: Provided fitParams must be of size [numChans, numTrials, 7]');
    end

    % Precompute 'k' (offset) for channels/trials that need fitting
    fixed_k_matrix = nan(numChans, numTrials);
    % Determine indices for the steady-state portion (last N points of fit window)
    fitIndices = find(fitMask);
    numSteadyPts = min(s.steadyStateLength, length(fitIndices));
    steadyIndices = fitIndices(end-numSteadyPts+1:end);
    
    % Precompute offsets using iteratively reweighted least squares
    for iT = 1:numTrials
        for iC = 1:numChans
            % Skip if valid provided params exist for this channel/trial
            if ~isempty(providedParams) && ~any(isnan(providedParams(iC, iT, :)))
                continue;
            end
            steadyState = squeeze(eegData(iC, steadyIndices, iT));
            fixed_k_matrix(iC, iT) = robustfit(ones(numSteadyPts, 1), steadyState, 'bisquare', 4.685, 'off');
        end
    end

    % Preallocate arrays for parfor slicing
    fitParams_par = nan(numChans, numTrials, 7);
    fitGOF_par    = cell(numChans, numTrials);
    fitFailed_par = false(numChans, numTrials);

    % Precompute median fit data for each trial (avoids broadcasting full eegData)
    fitData = eegData(:, fitMask, :);  % [chans x fitPnts x trials] - smaller slice
    medianFitData = nan(numChans, sum(fitMask), numTrials);
    for iTrial = 1:numTrials
        med_min = max(1, iTrial - s.expWin);
        med_max = min(numTrials, iTrial + s.expWin);
        these_k_vals = reshape(fixed_k_matrix(:, med_min:med_max), numChans, 1, []);
        medianFitData(:, :, iTrial) = median(fitData(:, :, med_min:med_max) ...
                                                - these_k_vals, 3);
    end
    clear fitData;  % free memory

    % Extract per-trial slabs for sliced input (avoids broadcasting eegData)
    % eegData is [chans x pnts x trials], each trial slab is sliced by parfor
    eegDataCell = cell(1, numTrials);
    for iTrial = 1:numTrials
        eegDataCell{iTrial} = eegData(:, :, iTrial);
    end
    clear eegData;  % free the large 3D array

    parfor iTrial = 1:numTrials
        trialData = eegDataCell{iTrial};
        trialMedian = medianFitData(:, :, iTrial);
        trialFitParams = nan(numChans, 7);
        trialFitGOF = cell(numChans, 1);
        trialFitFailed = false(numChans, 1);

        for iChan = 1:numChans
            signal = trialData(iChan, :)';   % [numPnts x 1]
            yFit   = signal(fitMask);

            try
                useProvided = false;
                if ~isempty(providedParams)
                    pBase = squeeze(providedParams(iChan, iTrial, :));
                    if ~any(isnan(pBase))
                        useProvided = true;
                    end
                end

                if useProvided
                    % Use pre-computed parameters as a basis and fit a single scale parameter
                    b = pBase(2); d = pBase(4); f = pBase(6); k = pBase(7);
                    
                    % Construct the design matrix with the three fixed decay rates
                    E1 = exp(-b * fitTimesS(:));
                    E2 = exp(-d * fitTimesS(:));
                    E3 = exp(-f * fitTimesS(:));
                    X = [E1, E2, E3];
                    
                    % Apply weights to the design matrix and target for weighted least squares
                    W_sqrt = sqrt(weights(:));
                    X_w = X .* W_sqrt;
                    Y_w = (yFit - k) .* W_sqrt;
                    
                    % Fit three independent amplitudes via weighted least squares
                    amps = X_w \ Y_w;
                    
                    % Reconstruct the optimized parameter vector with the new amplitudes
                    pOpt = pBase;
                    pOpt(1) = amps(1); % a
                    pOpt(3) = amps(2); % c
                    pOpt(5) = amps(3); % e
                    
                    resnorm = sum(((X * amps + k) - yFit).^2);
                else
                    % Compute median data along trial dimension
                    yFit_median = trialMedian(iChan, :)';

                    % Initialise per-channel start point
                    sp_ch = startPoint;
                    [~, maxIdx_ch] = max(abs(yFit_median));
                    sp_ch(1) = 10 * yFit_median(maxIdx_ch); % a
                    
                    % Calculate offset just for the median fit
                    steadyState = yFit_median(end-min(s.steadyStateLength, length(yFit_median))+1:end);
                    % Delta parameter for Huber Loss (tune based on expected artifact scale)
                    huberDelta = median(abs(steadyState - median(steadyState))) * 5; % 5x median absolute value as a heuristic
    
                    % Define the model internally and compute weighted Huber loss against MEDIAN data
                    huberLossObj = @(p) computeHuberLoss(p, fitTimesS(:), yFit_median(:), weights, huberDelta);
    
                    % Use fmincon (much faster overhead than 'fit')
                    options = optimoptions('fmincon', 'Display', 'off', ...
                        'Algorithm', 'sqp', 'MaxFunEvals', 1e4);
                    
                    lb_ch = lowerBounds;
                    ub_ch = upperBounds;
                                        
                    % Enforce same sign for a, c, e based on the initial peak
                    if sp_ch(1) >= 0
                        lb_ch([1, 3, 5]) = 0;
                        sp_ch(3) = abs(sp_ch(3));
                        sp_ch(5) = abs(sp_ch(5));
                    else
                        ub_ch([1, 3, 5]) = 0;
                        sp_ch(3) = -abs(sp_ch(3));
                        sp_ch(5) = -abs(sp_ch(5));
                    end
                    
                    [pOptFit, resnorm] = fmincon(huberLossObj, sp_ch, [],[],[],[], ...
                        lb_ch, ub_ch, [], options);

                    % Swap the median k out for the trial-specific k for the final subtraction
                    pOpt = [pOptFit(1:6), fixed_k_matrix(iChan, iTrial)];
                end

                a = pOpt(1); b = pOpt(2); c = pOpt(3);
                d = pOpt(4); e = pOpt(5); f = pOpt(6); k = pOpt(7);

                trialFitParams(iChan, :) = pOpt;
                trialFitGOF{iChan} = struct('resnorm', resnorm);
    
                % Evaluate fitted exponential curve over ALL epoch times and subtract
                fittedCurve = a*exp(-b * allTimesS(:)) + c*exp(-d * allTimesS(:)) + e*exp(-f * allTimesS(:)) + k;
    
                % Only subtract exponential from times >= artifact start (leave pre-TMS baseline untouched)
                subtractMask = allTimesS >= s.artifactTimespan(2);
                subtractVec  = k*ones(numPnts, 1);
                subtractVec(subtractMask) = fittedCurve(subtractMask);
    
                trialData(iChan, :) = (signal - subtractVec)';
    
            catch ME
                trialFitFailed(iChan) = true;
                warning('c_TMSEEG_fitAndRemoveDecayAndOffset: fit failed for chan %d trial %d: %s', ...
                    iChan, iTrial, ME.message);
            end
        end
        
        eegDataOut(:, :, iTrial) = trialData;
        fitParams_par(:, iTrial, :) = trialFitParams;
        fitGOF_par(:, iTrial) = trialFitGOF;
        fitFailed_par(:, iTrial) = trialFitFailed;
    end
    
    misc.fitParams = fitParams_par;
    misc.fitGOF = fitGOF_par;
    misc.fitFailed = fitFailed_par;
    
    EEG.data = eegDataOut;
    
    %% Optional diagnostic plot (mean across trials)
    if s.doPlot
        % Histograms of all fitted decay values (b, d, f) across all channels and trials
        allB = misc.fitParams(:, :, 2);  % [chans x trials]
        allD = misc.fitParams(:, :, 4);  % [chans x trials]
        allF = misc.fitParams(:, :, 6);  % [chans x trials]
        allB = allB(~misc.fitFailed & isfinite(allB));  % exclude failed/nan fits
        allD = allD(~misc.fitFailed & isfinite(allD));
        allF = allF(~misc.fitFailed & isfinite(allF));
    
        % Histograms of all fitted scale values (a, c, e) across all channels and trials
        allA = misc.fitParams(:, :, 1);
        allC = misc.fitParams(:, :, 3);
        allE = misc.fitParams(:, :, 5);
        allA = allA(~misc.fitFailed & isfinite(allA));
        allC = allC(~misc.fitFailed & isfinite(allC));
        allE = allE(~misc.fitFailed & isfinite(allE));

        figure('Name', 'Fitted decay parameter histograms');
    
        subplot(3,1,1);
        histogram(allB(:), 'NumBins', 30, 'FaceColor', [0.2 0.6 0.8]);
        title('Distribution of fast decay rate b (1/s) across all channels & trials');
        xlabel('b (1/s)'); ylabel('Count');
        xline(mean(allB(:)), 'r--', sprintf('Mean=%.1f', mean(allB(:))), 'LabelVerticalAlignment', 'bottom');
    
        subplot(3,1,2);
        histogram(allD(:), 'NumBins', 30, 'FaceColor', [0.8 0.4 0.2]);
        title('Distribution of medium fast decay rate d (1/s) across all channels & trials');
        xlabel('d (1/s)'); ylabel('Count');
        xline(mean(allD(:)), 'r--', sprintf('Mean=%.1f', mean(allD(:))), 'LabelVerticalAlignment', 'bottom');
    
        subplot(3,1,3);
        histogram(allF(:), 'NumBins', 30, 'FaceColor', [0.4 0.8 0.4]);
        title('Distribution of slow decay rate f (1/s) across all channels & trials');
        xlabel('f (1/s)'); ylabel('Count');
        xline(mean(allF(:)), 'r--', sprintf('Mean=%.1f', mean(allF(:))), 'LabelVerticalAlignment', 'bottom');

        figure('Name', 'Fitted scale parameter histograms');

        subplot(3,1,1);
        histogram(allA(:), 'NumBins', 30, 'FaceColor', [0.2 0.6 0.8]);
        title('Distribution of scale parameter a across all channels & trials');
        xlabel('a'); ylabel('Count');
        xline(mean(allA(:)), 'r--', sprintf('Mean=%.2f', mean(allA(:))), 'LabelVerticalAlignment', 'bottom');

        subplot(3,1,2);
        histogram(allC(:), 'NumBins', 30, 'FaceColor', [0.8 0.4 0.2]);
        title('Distribution of scale parameter c across all channels & trials');
        xlabel('c'); ylabel('Count');
        xline(mean(allC(:)), 'r--', sprintf('Mean=%.2f', mean(allC(:))), 'LabelVerticalAlignment', 'bottom');

        subplot(3,1,3);
        histogram(allE(:), 'NumBins', 30, 'FaceColor', [0.4 0.8 0.4]);
        title('Distribution of scale parameter e across all channels & trials');
        xlabel('e'); ylabel('Count');
        xline(mean(allE(:)), 'r--', sprintf('Mean=%.2f', mean(allE(:))), 'LabelVerticalAlignment', 'bottom');
    end
end

% Function to compute weighted Huber loss
function loss = computeHuberLoss(p, x, y, w, delta)
    % p = [a, b, c, d, e, f, k]
    yHat = p(1)*exp(-p(2)*x) + p(3)*exp(-p(4)*x) + p(5)*exp(-p(6)*x);
    r = abs(y - yHat);
    
    % Huber loss piecewise calculation
    quadraticMsk = r <= delta;
    linearMsk = r > delta;
    
    lossVec = zeros(size(r));
    lossVec(quadraticMsk) = 0.5 * r(quadraticMsk).^2;
    lossVec(linearMsk)    = delta * r(linearMsk) - 0.5 * delta^2;
    
    loss = sum(w .* lossVec);
    
    % Enforce same sign for amplitudes a (p(1)), c (p(3)), and e (p(5))
    signs = sign([p(1), p(3), p(5)]);
    signs = signs(signs ~= 0); % Ignore exactly zero amplitudes
    if ~isempty(signs) && any(signs ~= signs(1))
        loss = loss + 1e8; % Heavy penalty for mixed signs
    end
end