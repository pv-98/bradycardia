import wfdb
import numpy as np
from pathlib import Path
from scipy.signal import resample_poly, butter, filtfilt
import torch
from torch.utils.data import Dataset

class DataLoader:
    def __init__(self, root_dir, max_minutes=None):
        self.root = Path(root_dir)
        self.target_fs = 250
        self.max_minutes = max_minutes

    def downsample(self, signal, original_fs):
        if original_fs == 250:
            return signal
        elif original_fs == 500:
            return resample_poly(signal, up=1, down=2)
        else:
            raise ValueError("Unsupported sampling rate")

    def rescale_ann(self, samples, original_fs):
        scale = self.target_fs / original_fs
        samples = (samples * scale).astype(int)
        return samples


    def preprocess_ecg(self, ecg):
        low, high = 0.5, 40
        nyq = 0.5 * self.target_fs
        b, a = butter(4, [low/nyq, high/nyq], btype='band')
        return filtfilt(b, a, ecg)
    
    def preprocess_resp(self, resp):
        low, high = 0.05, 2.0
        nyq = 0.5 * self.target_fs
        b, a = butter(4, [low/nyq, high/nyq], btype='band')
        return filtfilt(b, a, resp)


    def load_infant(self, infant_id):
        ecg_name = f"infant{infant_id}_ecg"
        resp_name = f"infant{infant_id}_resp"

        # Load ECG signal
        ecg_record = wfdb.rdrecord(str(self.root / ecg_name))
        ecg = ecg_record.p_signal.squeeze()  # Assuming single channel ECG
        fs_ecg = ecg_record.fs
        print(f"Loaded ECG for Infant {infant_id} with original fs={fs_ecg} Hz")

        # Load Respiration signal
        resp_record = wfdb.rdrecord(str(self.root / resp_name))
        resp = resp_record.p_signal.squeeze()  # Assuming single channel Resp
        fs_resp = resp_record.fs

        # Load annotations
        atr = wfdb.rdann(str(self.root / ecg_name), 'atr')
        #print(f'brady onsets are {atr.sample}')
        qrs = wfdb.rdann(str(self.root / ecg_name), 'qrsc')
        #print(f'qrs is {qrs.sample}')
        resp_ann = wfdb.rdann(str(self.root / resp_name), 'resp')

        # Downsample signals
        ecg = self.downsample(ecg, fs_ecg)

        if fs_resp == 500:
            resp = resample_poly(resp, up=1, down=2)
            fs_resp = 250
        elif fs_resp == 50:
            # Upsample 50 Hz → 250 Hz (x5)
            resp = resample_poly(resp, up=5, down=1)
            fs_resp = 250

        # ---- Rescale annotations ----
        r_peaks = self.rescale_ann(qrs.sample, fs_ecg)
        #print(f"Rescaled R-peaks for Infant {infant_id}: {r_peaks}")
        brady_onsets = self.rescale_ann(atr.sample, fs_ecg)
        #print(f"Rescaled Brady Onsets for Infant {infant_id}: {brady_onsets}")

        if resp_record.fs == 500:
            resp_peaks = (resp_ann.sample / 2).astype(int)
        elif resp_record.fs == 50:
            resp_peaks = (resp_ann.sample * 5).astype(int)
        else:
            resp_peaks = resp_ann.sample

        # ---- Filter ECG ----
        ecg = self.preprocess_ecg(ecg)

        # ---- Limit duration if specified ----
        if self.max_minutes is not None:
            max_samples = int(self.max_minutes * 60 * self.target_fs)

            ecg = ecg[:max_samples]
            resp = resp[:max_samples]

            r_peaks = r_peaks[r_peaks < max_samples]
            brady_onsets = brady_onsets[brady_onsets < max_samples]
            resp_peaks = resp_peaks[resp_peaks < max_samples]


        # # ---- Align lengths ----
        # min_len = min(len(ecg), len(resp))
        # ecg = ecg[:min_len]
        # resp = resp[:min_len]

        return {
            "ecg": ecg,
            "resp": resp,
            "r_peaks": r_peaks,
            "resp_peaks": resp_peaks,  
            "brady_onsets": brady_onsets,  
            "fs": 250
        }



def create_brady_labels(ecg_length, brady_onsets, fs=250):
    """
    ecg_length: total number of ECG samples
    brady_onsets: array of brady onset sample indices
    fs: sampling frequency (default 250 Hz)

    Returns:
        labels: numpy array of shape (ecg_length,)
    """

    labels = np.zeros(ecg_length, dtype=np.int8)

    pre_samples = 5 * 60 * fs      # 5 minutes
    post_samples = 5 * fs          # 5 seconds

    for onset in brady_onsets:

        start = max(0, onset - pre_samples)
        end = min(ecg_length, onset + post_samples)

        labels[start:end] = 1

    return labels


# def create_windows(signal, labels, fs=250, window_sec=30, stride_sec=10):
#     """
#     signal: (T,)
#     labels: (T,)
#     """

#     window_size = window_sec * fs
#     stride = stride_sec * fs

#     windows = []
#     window_labels = []

#     for start in range(0, len(signal) - window_size, stride):
#         end = start + window_size

#         window = signal[start:end]
#         label_segment = labels[start:end]

#         # Window label = 1 if ANY brady label inside
#         window_label = 1 if label_segment.max() > 0 else 0

#         windows.append(window[:, None])  # add channel dim
#         window_labels.append(window_label)

#     return np.array(windows), np.array(window_labels)


# def build_dataset(root_dir, infant_ids):
    
#     loader = DataLoader(root_dir)

#     all_windows = []
#     all_labels = []

#     for infant_id in infant_ids:

#         data = loader.load_infant(infant_id)

#         ecg = data["ecg"]
#         brady_onsets = data["brady_onsets"]
#         fs = data["fs"]

#         labels = create_brady_labels(len(ecg), brady_onsets, fs)

#         windows, window_labels = create_windows(ecg, labels, fs)

#         all_windows.append(windows)
#         all_labels.append(window_labels)

#     X = np.concatenate(all_windows, axis=0)
#     y = np.concatenate(all_labels, axis=0)

#     return X, y


# class ECGWindowDataset(Dataset):
#     def __init__(self, X, y):
#         self.X = torch.tensor(X, dtype=torch.float32)
#         self.y = torch.tensor(y, dtype=torch.float32)

#     def __len__(self):
#         return len(self.X)

#     def __getitem__(self, idx):
#         x = self.X[idx]

#         # Normalize per window (VERY important)
#         x = (x - x.mean()) / (x.std() + 1e-6)

#         return x, self.y[idx]



class ECGInfantDataset(Dataset):
    def __init__(self, root_dir, infant_ids,
                 window_sec=30, stride_sec=10, fs=250, max_minutes=None):

        self.loader = DataLoader(root_dir, max_minutes=max_minutes)
        self.window_size = window_sec * fs
        self.stride = stride_sec * fs
        self.fs = fs

        self.data_cache = {}
        self.samples = []

        for infant_id in infant_ids:

            data = self.loader.load_infant(infant_id)

            ecg = data["ecg"]
            brady_onsets = data["brady_onsets"]

            labels = create_brady_labels(len(ecg), brady_onsets, fs)

            self.data_cache[infant_id] = {
                "ecg": ecg,
                "labels": labels
            }

            for start in range(0, len(ecg) - self.window_size, self.stride):
                self.samples.append((infant_id, start))

        print(f"Total windows: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        infant_id, start = self.samples[idx]
        end = start + self.window_size

        ecg = self.data_cache[infant_id]["ecg"]
        labels = self.data_cache[infant_id]["labels"]

        window = ecg[start:end]
        label_segment = labels[start:end]

        window_label = 1 if label_segment.max() > 0 else 0

        window = (window - window.mean()) / (window.std() + 1e-6)

        window = torch.tensor(window[:, None], dtype=torch.float32)
        label = torch.tensor([window_label], dtype=torch.float32)


        return window, label

# loader = DataLoader("preterm-infant-cardio-respiratory-signals-database-1.0.0")
# for infant_id in range(1, 11):
#     data = loader.load_infant(infant_id)

#     ecg = data["ecg"]
#     brady_onsets = data["brady_onsets"]
#     fs = data["fs"]

#     # Create per-sample labels
#     labels = create_brady_labels(len(ecg), brady_onsets, fs)

#     print("ECG shape:", ecg.shape)
#     print("Labels shape:", labels.shape)
#     print("Positive ratio:", labels.mean())  

#     ecg = data["ecg"]
#     r_peaks = data["r_peaks"]
#     brady_onsets = data["brady_onsets"]
#     fs = data["fs"]
#     import matplotlib.pyplot as plt
#     import numpy as np

#     # -----------------------------
#     # 1️⃣ Plot random 10-second ECG segment
#     # -----------------------------

#     duration_sec = 20
#     samples = int(duration_sec * fs)

#     # Choose a safe starting point
#     start_idx = 5 * fs  # start at 5 seconds to avoid edge artifacts
#     end_idx = start_idx + samples

#     time = np.arange(start_idx, end_idx) / fs

#     plt.figure(figsize=(14,4))
#     plt.plot(time, ecg[start_idx:end_idx], label="Filtered ECG")

#     # R-peaks inside window
#     r_in_window = r_peaks[(r_peaks >= start_idx) & (r_peaks < end_idx)]

#     plt.scatter(r_in_window/fs, ecg[r_in_window],
#                 color='red', s=20, label="R-peaks")

#     plt.title("ECG with R-Peaks (10-sec Segment)")
#     plt.xlabel("Time (seconds)")
#     plt.ylabel("Amplitude")
#     plt.legend()
#     plt.show()


#     # -----------------------------
#     # 2️⃣ Plot Around First Brady Event
#     # -----------------------------

#     if len(brady_onsets) > 0:
#         event = brady_onsets[0]

#         window_sec = 30
#         window_samples = int(window_sec * fs)

#         start = max(0, event - window_samples)
#         end = min(len(ecg), event + window_samples)

#         time = np.arange(start, end) / fs

#         plt.figure(figsize=(14,5))
#         plt.plot(time, ecg[start:end], label="Filtered ECG")

#         # R-peaks in window
#         r_local = r_peaks[(r_peaks >= start) & (r_peaks <= end)]
#         plt.scatter(r_local/fs, ecg[r_local],
#                     color='green', s=20, label="R-peaks")

#         # Brady onset marker
#         plt.axvline(event/fs, color='red',
#                     linewidth=2, label="Brady Onset")

#         plt.title("ECG Around Bradycardia Event")
#         plt.xlabel("Time (seconds)")
#         plt.legend()
#         plt.show()


#     # -----------------------------
#     # 3️⃣ Plot Heart Rate Around Brady Event
#     # -----------------------------

#     # Compute RR and HR
#     rr = np.diff(r_peaks) / fs
#     rr_times = r_peaks[1:] / fs
#     hr = 60 / rr

#     if len(brady_onsets) > 0:
#         event_time = brady_onsets[0] / fs

#         mask = (rr_times > event_time - 60) & (rr_times < event_time + 20)

#         plt.figure(figsize=(12,4))
#         plt.plot(rr_times[mask], hr[mask], label="Heart Rate")
#         plt.axhline(100, linestyle='--', color='black', label="100 BPM")
#         plt.axvline(event_time, color='red', label="Brady Onset")

#         plt.title("Heart Rate Around Bradycardia")
#         plt.xlabel("Time (sec)")
#         plt.ylabel("BPM")
#         plt.legend()
#         plt.show()
