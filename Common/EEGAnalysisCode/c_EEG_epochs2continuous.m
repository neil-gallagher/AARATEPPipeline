function continuousEEG = c_EEG_epochs2continuous(epochedEEG, epochedEEG_lastpulse, originalContinuousEEG, artifactStart)
% c_EEG_epochs2continuous - Reconstruct continuous EEG from epoched data using priority overwriting
%
% Inputs:
%   epochedEEG            : EEGLAB structure with standard epoched data
%   epochedEEG_lastpulse  : EEGLAB structure with lastpulse epoched data
%   originalContinuousEEG : Original continuous EEGLAB structure (for reference and fallback)
%
% Output:
%   continuousEEG : Reconstructed continuous EEGLAB structure

nContinuousSamples = size(originalContinuousEEG.data, 2);
nChans             = size(originalContinuousEEG.data, 1);

% Base data and priority tracker
continuousData = originalContinuousEEG.data;
bestPriority   = 1e3*ones(1, nContinuousSamples);
isOriginal     = true(1, nContinuousSamples); % Track which samples stay as original data

% Build a lookup: urevent value -> index into originalContinuousEEG.event
urevents = [originalContinuousEEG.event.urevent];
contLatencies = [originalContinuousEEG.event.latency];

datasets = {epochedEEG, epochedEEG_lastpulse};

for iDS = 1:2
    ds = datasets{iDS};
    if isempty(ds)
        continue;
    end
    
    numEpochs = ds.trials;
    epochUpdates = cell(1, numEpochs);
    
    % Pre-extract data for efficient parfor slicing/broadcasting
    epochStruct = ds.epoch;
    srate = ds.srate;
    xmin = ds.xmin;
    pnts = ds.pnts;
    times = ds.times;
    dsData = ds.data;
    
    parfor iEpoch = 1:numEpochs
        epochInfo = epochStruct(iEpoch);
        epochDataFull = dsData(:, :, iEpoch); % Slice smoothly for parfor

        % eventurevent and eventlatency may be cell arrays; unwrap them
        eventUrevent = epochInfo.eventurevent;
        eventLatency = epochInfo.eventlatency;   % ms relative to epoch t=0
        if iscell(eventUrevent),  eventUrevent = [eventUrevent{:}];  end
        if iscell(eventLatency),  eventLatency = [eventLatency{:}];  end

        % Find the time-locking event (closest latency to 0 ms)
        [~, anchorIdx]         = min(abs(eventLatency));
        anchorUrevent          = eventUrevent(anchorIdx);
        anchorLatencyInEpochMs = eventLatency(anchorIdx);

        % Match to original continuous event via urevent field
        contEventIdx = find(urevents == anchorUrevent, 1);
        if isempty(contEventIdx)
            continue;
        end

        % Latency of anchor event in continuous data (1-based samples)
        anchorLatencyContSamples = contLatencies(contEventIdx);

        % 1-based sample index of anchor within the epoch
        anchorSampleInEpoch = round(anchorLatencyInEpochMs / 1000 * srate) ...
                              - round(xmin * srate) + 1;

        % Continuous index of epoch sample 1
        contStart = anchorLatencyContSamples - (anchorSampleInEpoch - 1);
        contEnd   = contStart + pnts - 1;

        % Clamp to valid continuous range
        epochSampleStart = 1;
        epochSampleEnd   = pnts;

        if contStart < 1
            epochSampleStart = epochSampleStart + (1 - contStart);
            contStart = 1;
        end
        if contEnd > nContinuousSamples
            epochSampleEnd = epochSampleEnd - (contEnd - nContinuousSamples);
            contEnd = nContinuousSamples;
        end

        if contStart > contEnd || epochSampleStart > epochSampleEnd
            continue;
        end

        contRange  = contStart:contEnd;
        epochRange = epochSampleStart:epochSampleEnd;

        if length(contRange) ~= length(epochRange)
            continue;
        end

        % Priority: Combine logical tier base score with latency in epoch
        % Time vector in ms for this current epoch
        epochTimesMs = times(epochRange);
        
        isPostAnchor = epochTimesMs > artifactStart*1e3;
        
        % Order of precedence (spacings of 10,000,000 to prevent any ms latency overlap):
        % 1. Post-artifact, lastpulse EEG   (base: 20,000,001)
        % 2. Post-artifact, standard EEG    (base: 20,000,000)
        % 3. Pre-artifact,  lastpulse EEG   (base:          1)
        % 4. Pre-artifact,  standard EEG    (base:          0)
        baseScore = isPostAnchor * 2e7 + (iDS - 1) * 1;
        
        samplePriorities = baseScore - epochTimesMs;
        
        % Store result so we can update sequentially and avoid race conditions
        epochUpdates{iEpoch} = {contRange, epochDataFull(:, epochRange), samplePriorities};
    end
    
    % Sequentially apply resolving priorities
    for iEpoch = 1:numEpochs
        if isempty(epochUpdates{iEpoch})
            continue;
        end
        
        contRange = epochUpdates{iEpoch}{1};
        epochData = epochUpdates{iEpoch}{2};
        samplePriorities = epochUpdates{iEpoch}{3};
        
        % Overwrite data where priority is strictly greater
        betterIdx = samplePriorities > bestPriority(contRange);
        
        if any(betterIdx)
            contToUpdate = contRange(betterIdx);
            continuousData(:, contToUpdate) = epochData(:, betterIdx);
            bestPriority(contToUpdate)      = samplePriorities(betterIdx);
            isOriginal(contToUpdate)        = false;
        end
    end
end

% --- Process remaining segments of original continuous data
nyq = originalContinuousEEG.srate / 2;
[b, a] = butter(4, 1.0 / nyq, 'high');

paddedOrig = [false, isOriginal, false];
starts = find(paddedOrig(2:end) & ~paddedOrig(1:end-1));
ends   = find(~paddedOrig(2:end) & paddedOrig(1:end-1)) - 1;

for iSeg = 1:length(starts)
    idx = starts(iSeg):ends(iSeg);
    segData = continuousData(:, idx);
    
    % Subtract mean
    segData = segData - mean(segData, 2);
    
    % High-pass filter (only if segment is long enough for filtfilt)
    if length(idx) > 3 * max(length(b), length(a))
        padLen = min(3 * max(length(b), length(a)), size(segData, 2) - 1);
        segDataPadded = [fliplr(segData(:, 1:padLen)), segData, fliplr(segData(:, end-padLen+1:end))];
        segDataFiltered = filtfilt(b, a, double(segDataPadded)')';
        segData = segDataFiltered(:, padLen+1:end-padLen);
    elseif length(idx) > 0
        warning('Untouched segment %d - %d is too short to high-pass filter, only subtracting mean.', starts(iSeg), ends(iSeg));
    end
    
    continuousData(:, idx) = segData;
end

% --- Assemble output structure
continuousEEG        = originalContinuousEEG;
continuousEEG.data   = continuousData;
continuousEEG.trials = 1;
continuousEEG.pnts   = nContinuousSamples;
continuousEEG.xmin   = originalContinuousEEG.xmin;
continuousEEG.xmax   = originalContinuousEEG.xmax;
continuousEEG.times  = originalContinuousEEG.times;

if isfield(continuousEEG, 'epoch')
    continuousEEG.epoch = [];
end
if isfield(continuousEEG, 'epochdescription')
    continuousEEG = rmfield(continuousEEG, 'epochdescription');
end

end
