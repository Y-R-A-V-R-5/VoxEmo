"""Plain-language description of each feature family (used by the web app and the notebooks)."""

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

CATALOG = {
    "mfcc": {
        "title": "MFCC", "short": "Mel-frequency cepstral coefficients",
        "measures": "The shape of the spectral envelope, which mostly reflects the vocal-tract configuration (timbre).",
        "how": "Log mel spectrum, then a discrete cosine transform. Low coefficients describe the broad envelope, "
               "high ones the fine detail. c0 tracks overall loudness.",
        "emotion": "Voice quality changes with arousal: angry speech is brighter, sad speech is duller.",
        "coefficients": "N coefficients are computed and the slice x..y is kept."},
    "mfcc_delta": {
        "title": "MFCC delta", "short": "First derivative of MFCC",
        "measures": "How quickly the timbre changes from frame to frame.",
        "how": "Local regression slope of each MFCC over neighbouring frames.",
        "emotion": "Excited speech changes faster than calm speech.",
        "coefficients": "Follows the same x/y/N slice as MFCC."},
    "mfcc_delta2": {
        "title": "MFCC delta-delta", "short": "Second derivative of MFCC",
        "measures": "The acceleration of timbre change.", "how": "Delta of the delta.",
        "emotion": "Captures abrupt, emphatic articulation.",
        "coefficients": "Follows the same x/y/N slice as MFCC."},
    "mel": {
        "title": "Log-mel spectrogram", "short": "Energy per perceptual frequency band",
        "measures": "How much energy sits in each band, on a scale that mimics human hearing.",
        "how": "STFT power spectrum pooled by triangular mel filters, then converted to dB.",
        "emotion": "Shows where the energy is: high-frequency emphasis for anger or fear, low for sadness.",
        "coefficients": "N is the number of mel bands. Low indices are low frequencies."},
    "chroma": {
        "title": "Chroma", "short": "Energy per pitch class",
        "measures": "Which of the 12 musical notes (C to B) carry energy, ignoring octave.",
        "how": "Spectrum folded onto 12 pitch classes.",
        "emotion": "Weak for speech, since speech is not tonal like music, but cheap to test.",
        "coefficients": "12 bins, one per semitone."},
    "spectral": {
        "title": "Spectral shape", "short": "Centroid, bandwidth, roll-off, flatness, contrast",
        "measures": "Brightness (centroid), spread (bandwidth), high-frequency cut-off (roll-off), "
                    "noisiness (flatness) and peak-to-valley level per band (contrast).",
        "how": "Statistics of the magnitude spectrum in every frame.",
        "emotion": "Anger and fear are brighter and noisier than sadness.", "coefficients": "Fixed set, no slice."},
    "energy": {
        "title": "Energy", "short": "RMS and zero-crossing rate",
        "measures": "Loudness (RMS) and how often the waveform crosses zero, a rough noisiness/pitch cue (ZCR).",
        "how": "Root-mean-square amplitude and sign changes per frame.",
        "emotion": "Loudness is a strong arousal cue.", "coefficients": "Fixed set, no slice."},
    "pitch": {
        "title": "Pitch (F0)", "short": "Fundamental frequency and voicing",
        "measures": "How high the voice is (log2 F0) and whether each frame is voiced.",
        "how": "Probabilistic YIN (pYIN) tracking. The slowest feature to compute.",
        "emotion": "Happy and angry speech is higher and more variable in pitch.", "coefficients": "Fixed set, no slice."},
    "voice_quality": {
        "title": "Voice quality", "short": "Jitter, shimmer, harmonics-to-noise",
        "measures": "Cycle-to-cycle irregularity of pitch and loudness, and breathiness.",
        "how": "Praat measures, computed once per clip.", "emotion": "Distinguishes tense from relaxed voices.",
        "coefficients": "Fixed set, no slice."},
}
