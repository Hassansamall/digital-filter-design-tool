import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class FilterDesignerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FIR / IIR Filter Designer")
        self.root.geometry("1100x750")

        self.b = None
        self.a = None

        self.create_widgets()
        self.update_ui_state()

    def create_widgets(self):
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)

        row = 0
        ttk.Label(control_frame, text="Design Method:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.method_var = tk.StringVar(value="FIR Window")
        self.method_cb = ttk.Combobox(control_frame, textvariable=self.method_var, state="readonly",
                                      values=["FIR Window", "FIR Parks-McClellan", "IIR Butterworth", "IIR Chebyshev I", "IIR Chebyshev II"])
        self.method_cb.grid(row=row, column=1, pady=2)
        self.method_cb.bind("<<ComboboxSelected>>", self.update_ui_state)

        row += 1
        ttk.Label(control_frame, text="Filter Type:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.type_var = tk.StringVar(value="lowpass")
        self.type_cb = ttk.Combobox(control_frame, textvariable=self.type_var, state="readonly",
                                    values=["lowpass", "highpass", "bandpass", "bandstop"])
        self.type_cb.grid(row=row, column=1, pady=2)
        self.type_cb.bind("<<ComboboxSelected>>", self.update_ui_state)

        row += 1
        self.auto_order_var = tk.BooleanVar(value=False)
        self.auto_order_cb = ttk.Checkbutton(control_frame, text="Auto Calculate Order", variable=self.auto_order_var, command=self.update_ui_state)
        self.auto_order_cb.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=5)

        row += 1
        self.order_label = ttk.Label(control_frame, text="Order:")
        self.order_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.order_var = tk.StringVar(value="31")
        self.order_entry = ttk.Entry(control_frame, textvariable=self.order_var, width=10)
        self.order_entry.grid(row=row, column=1, sticky=tk.W, pady=2)

        row += 1
        ttk.Label(control_frame, text="Sampling Freq (Hz):").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.fs_var = tk.StringVar(value="1000")
        ttk.Entry(control_frame, textvariable=self.fs_var, width=10).grid(row=row, column=1, sticky=tk.W, pady=2)

        row += 1
        ttk.Label(control_frame, text="Cutoff 1 (Hz):").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.fc1_var = tk.StringVar(value="100")
        ttk.Entry(control_frame, textvariable=self.fc1_var, width=10).grid(row=row, column=1, sticky=tk.W, pady=2)

        row += 1
        self.fc2_label = ttk.Label(control_frame, text="Cutoff 2 (Hz):")
        self.fc2_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.fc2_var = tk.StringVar(value="200")
        self.fc2_entry = ttk.Entry(control_frame, textvariable=self.fc2_var, width=10)
        self.fc2_entry.grid(row=row, column=1, sticky=tk.W, pady=2)
        
        row += 1
        ttk.Separator(control_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=5)
        
        row += 1
        self.trans_width_label = ttk.Label(control_frame, text="Transition Width (Hz):")
        self.trans_width_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.trans_width_var = tk.StringVar(value="20")
        self.trans_width_entry = ttk.Entry(control_frame, textvariable=self.trans_width_var, width=10)
        self.trans_width_entry.grid(row=row, column=1, sticky=tk.W, pady=2)

        row += 1
        self.atten_stop_label = ttk.Label(control_frame, text="Stopband Atten (dB):")
        self.atten_stop_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.atten_stop_var = tk.StringVar(value="40")
        self.atten_stop_entry = ttk.Entry(control_frame, textvariable=self.atten_stop_var, width=10)
        self.atten_stop_entry.grid(row=row, column=1, sticky=tk.W, pady=2)
        
        row += 1
        ttk.Separator(control_frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=5)

        row += 1
        self.window_label = ttk.Label(control_frame, text="Window:")
        self.window_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.window_var = tk.StringVar(value="hamming")
        self.window_cb = ttk.Combobox(control_frame, textvariable=self.window_var, state="readonly",
                                      values=["hamming", "hann", "blackman", "boxcar"])
        self.window_cb.grid(row=row, column=1, pady=2)

        row += 1
        self.ripple_label = ttk.Label(control_frame, text="Ripple (dB):")
        self.ripple_label.grid(row=row, column=0, sticky=tk.W, pady=2)
        self.ripple_var = tk.StringVar(value="0.5")
        self.ripple_entry = ttk.Entry(control_frame, textvariable=self.ripple_var, width=10)
        self.ripple_entry.grid(row=row, column=1, sticky=tk.W, pady=2)

        row += 1
        ttk.Button(control_frame, text="Design Filter", command=self.design_filter).grid(row=row, column=0, columnspan=2, pady=10)
        row += 1
        ttk.Button(control_frame, text="Apply to Test Signal", command=self.apply_test_signal).grid(row=row, column=0, columnspan=2, pady=5)
        row += 1
        ttk.Button(control_frame, text="Save C Header", command=self.save_c_header).grid(row=row, column=0, columnspan=2, pady=5)

        # Plot frame with Notebook
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(plot_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Tab 1: Frequency & General
        tab1 = ttk.Frame(self.notebook)
        self.notebook.add(tab1, text="Frequency & General")
        self.fig1, self.axs1 = plt.subplots(2, 2, figsize=(8, 6))
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=tab1)
        self.canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Tab 2: Time Domain
        tab2 = ttk.Frame(self.notebook)
        self.notebook.add(tab2, text="Time Domain")
        self.fig2, self.axs2 = plt.subplots(2, 1, figsize=(8, 6))
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=tab2)
        self.canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_ui_state(self, event=None):
        method = self.method_var.get()
        ftype = self.type_var.get()
        auto = self.auto_order_var.get()

        if ftype in ["bandpass", "bandstop"]:
            self.fc2_entry.state(['!disabled'])
        else:
            self.fc2_entry.state(['disabled'])

        if auto:
            self.order_entry.state(['disabled'])
            self.trans_width_entry.state(['!disabled'])
            self.atten_stop_entry.state(['!disabled'])
        else:
            self.order_entry.state(['!disabled'])
            self.trans_width_entry.state(['disabled'])
            self.atten_stop_entry.state(['disabled'])

        if "Chebyshev II" in method:
            self.ripple_label.config(text="Attenuation (dB):")
            if self.ripple_var.get() == "0.5":
                self.ripple_var.set("40")
        else:
            self.ripple_label.config(text="Passband Ripple (dB):")
            if self.ripple_var.get() == "40":
                self.ripple_var.set("0.5")

        if "FIR Window" in method:
            self.window_cb.state(['!disabled'] if not auto else ['disabled'])
            self.ripple_entry.state(['disabled'])
        elif "FIR Parks-McClellan" in method:
            self.window_cb.state(['disabled'])
            self.ripple_entry.state(['disabled'])
        else:
            self.window_cb.state(['disabled'])
            self.ripple_entry.state(['!disabled'])

    def get_params(self):
        try:
            fs = float(self.fs_var.get())
            fc1 = float(self.fc1_var.get())
            
            ftype = self.type_var.get()
            if ftype in ["bandpass", "bandstop"]:
                fc2 = float(self.fc2_var.get())
                cutoffs = [fc1, fc2]
            else:
                cutoffs = fc1
                
            return fs, cutoffs, ftype
        except ValueError:
            messagebox.showerror("Error", "Invalid numerical parameters")
            return None

    def design_filter(self):
        params = self.get_params()
        if not params: return
        fs, cutoffs, ftype = params
        method = self.method_var.get()
        auto = self.auto_order_var.get()
        nyq = 0.5 * fs

        try:
            self.a = [1.0] # Default for FIR
            
            if auto:
                tw = float(self.trans_width_var.get())
                atten = float(self.atten_stop_var.get())
                rp = float(self.ripple_var.get()) if not ("FIR" in method) else 0.5
                
                if "IIR" in method:
                    if ftype == "lowpass":
                        wp = cutoffs
                        ws = cutoffs + tw
                    elif ftype == "highpass":
                        wp = cutoffs
                        ws = cutoffs - tw
                    elif ftype == "bandpass":
                        wp = cutoffs
                        ws = [cutoffs[0] - tw, cutoffs[1] + tw]
                    else: # bandstop
                        wp = cutoffs
                        ws = [cutoffs[0] + tw, cutoffs[1] - tw]

                    if isinstance(ws, list):
                        ws = [max(1e-3, min(nyq - 1e-3, w)) for w in ws]
                    else:
                        ws = max(1e-3, min(nyq - 1e-3, ws))

                    if method == "IIR Butterworth":
                        order, Wn = signal.buttord(wp, ws, rp, atten, fs=fs)
                        cutoffs = Wn
                    elif method == "IIR Chebyshev I":
                        order, Wn = signal.cheb1ord(wp, ws, rp, atten, fs=fs)
                        cutoffs = Wn
                    elif method == "IIR Chebyshev II":
                        order, Wn = signal.cheb2ord(wp, ws, rp, atten, fs=fs)
                        cutoffs = Wn
                        
                elif "FIR" in method:
                    numtaps, beta = signal.kaiserord(atten, tw / nyq)
                    order = numtaps - 1
                    
                self.order_var.set(str(order))
            else:
                order = int(self.order_var.get())

            if method == "FIR Window":
                window = self.window_var.get()
                pass_zero = 'bandpass' if ftype == 'bandpass' else 'bandstop' if ftype == 'bandstop' else 'lowpass' if ftype == 'lowpass' else 'highpass'
                    
                numtaps = order + 1
                if pass_zero in ['highpass', 'bandstop'] and numtaps % 2 == 0:
                    numtaps += 1

                if auto:
                    window = ('kaiser', beta)
                    self.window_cb.set('kaiser (auto)')

                self.b = signal.firwin(numtaps, cutoffs, window=window, pass_zero=pass_zero, fs=fs)
                
            elif method == "FIR Parks-McClellan":
                numtaps = order + 1
                tw = float(self.trans_width_var.get()) if auto else 0.05 * nyq
                
                if ftype == "lowpass":
                    bands = [0, cutoffs, cutoffs + tw, nyq]
                    desired = [1, 0]
                elif ftype == "highpass":
                    if numtaps % 2 == 0: numtaps += 1
                    bands = [0, cutoffs - tw, cutoffs, nyq]
                    desired = [0, 1]
                elif ftype == "bandpass":
                    bands = [0, cutoffs[0] - tw, cutoffs[0], cutoffs[1], cutoffs[1] + tw, nyq]
                    desired = [0, 1, 0]
                elif ftype == "bandstop":
                    if numtaps % 2 == 0: numtaps += 1
                    bands = [0, cutoffs[0] - tw, cutoffs[0], cutoffs[1], cutoffs[1] + tw, nyq]
                    desired = [1, 0, 1]
                    
                bands = [max(0, min(nyq, b)) for b in bands]
                bands[0] = 0; bands[-1] = nyq
                for i in range(1, len(bands)):
                    if bands[i] <= bands[i-1]:
                        bands[i] = bands[i-1] + 1e-3
                bands[-1] = nyq
                self.b = signal.remez(numtaps, bands, desired, fs=fs)
                
            elif method == "IIR Butterworth":
                self.b, self.a = signal.butter(order, cutoffs, btype=ftype, fs=fs)
                
            elif method == "IIR Chebyshev I":
                rp = float(self.ripple_var.get())
                self.b, self.a = signal.cheby1(order, rp, cutoffs, btype=ftype, fs=fs)
                
            elif method == "IIR Chebyshev II":
                rs = float(self.ripple_var.get())
                if auto: rs = atten
                self.b, self.a = signal.cheby2(order, rs, cutoffs, btype=ftype, fs=fs)

            self.plot_filter(fs)
            self.notebook.select(0)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to design filter: {str(e)}")

    def plot_filter(self, fs):
        self.axs1[0,0].clear()
        self.axs1[0,1].clear()
        self.axs1[1,0].clear()
        self.axs1[1,1].clear()
        self.axs2[0].clear()
        self.axs2[1].clear()
        
        w, h = signal.freqz(self.b, self.a, worN=2000, fs=fs)
        
        mag = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
        self.axs1[0,0].plot(w, mag, 'b')
        self.axs1[0,0].set_title('Magnitude Response')
        self.axs1[0,0].set_ylabel('Amplitude (dB)')
        self.axs1[0,0].grid(True)
        
        phase = np.unwrap(np.angle(h))
        self.axs1[0,1].plot(w, phase, 'g')
        self.axs1[0,1].set_title('Phase Response')
        self.axs1[0,1].set_ylabel('Phase (rad)')
        self.axs1[0,1].grid(True)
        
        z, p, k = signal.tf2zpk(self.b, self.a)
        unit_circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--')
        self.axs1[1,0].add_patch(unit_circle)
        if len(z) > 0:
            self.axs1[1,0].scatter(np.real(z), np.imag(z), marker='o', facecolors='none', edgecolors='b', s=50, label='Zeros')
        if len(p) > 0:
            self.axs1[1,0].scatter(np.real(p), np.imag(p), marker='x', color='r', s=50, label='Poles')
        
        max_val = max(1.5, max(abs(np.concatenate([z, p, [1.5]])) if len(z) > 0 or len(p) > 0 else [1.5]))
        self.axs1[1,0].set_xlim([-max_val, max_val])
        self.axs1[1,0].set_ylim([-max_val, max_val])
        self.axs1[1,0].set_aspect('equal')
        self.axs1[1,0].set_title('Pole-Zero Map')
        self.axs1[1,0].grid(True)
        self.axs1[1,0].axhline(0, color='k', lw=1)
        self.axs1[1,0].axvline(0, color='k', lw=1)
        if len(z) > 0 or len(p) > 0:
            self.axs1[1,0].legend(loc='upper right', fontsize=8)

        self.axs1[1,1].set_title('Test Signal (Run Apply to View)')
        self.axs1[1,1].grid(True)
        self.fig1.tight_layout()
        self.canvas1.draw()

        num_samples = min(200, int(fs))
        impulse = np.zeros(num_samples)
        impulse[0] = 1.0
        response_imp = signal.lfilter(self.b, self.a, impulse)
        t_imp = np.arange(num_samples) / fs
        
        self.axs2[0].plot(t_imp, response_imp, 'm')
        self.axs2[0].set_title('Impulse Response')
        self.axs2[0].set_ylabel('Amplitude')
        self.axs2[0].grid(True)

        step = np.ones(num_samples)
        response_step = signal.lfilter(self.b, self.a, step)
        
        self.axs2[1].plot(t_imp, response_step, 'c')
        self.axs2[1].set_title('Step Response')
        self.axs2[1].set_xlabel('Time [s]')
        self.axs2[1].set_ylabel('Amplitude')
        self.axs2[1].grid(True)

        self.fig2.tight_layout()
        self.canvas2.draw()

    def apply_test_signal(self):
        if self.b is None:
            messagebox.showinfo("Info", "Please design a filter first.")
            return
            
        params = self.get_params()
        if not params: return
        fs, cutoffs, _ = params
        
        t = np.arange(0, 1.0, 1.0/fs)
        if isinstance(cutoffs, list):
            freq1 = cutoffs[0] * 0.5
            freq2 = cutoffs[1] * 1.5
        else:
            freq1 = cutoffs * 0.5
            freq2 = cutoffs * 1.5
            
        clean_signal = np.sin(2 * np.pi * freq1 * t)
        noise = 0.5 * np.sin(2 * np.pi * freq2 * t) + 0.1 * np.random.randn(len(t))
        test_signal = clean_signal + noise
        
        filtered_signal = signal.lfilter(self.b, self.a, test_signal)
        
        self.axs1[1,1].clear()
        self.axs1[1,1].plot(t[:200], test_signal[:200], label='Original', alpha=0.7)
        self.axs1[1,1].plot(t[:200], filtered_signal[:200], label='Filtered', linewidth=2)
        self.axs1[1,1].set_title('Test Signal Result')
        self.axs1[1,1].set_xlabel('Time [s]')
        self.axs1[1,1].legend(loc='upper right', fontsize=8)
        self.axs1[1,1].grid(True)
        self.fig1.tight_layout()
        self.canvas1.draw()

    def save_c_header(self):
        if self.b is None:
            messagebox.showinfo("Info", "Please design a filter first.")
            return
            
        filepath = filedialog.asksaveasfilename(defaultextension=".h", filetypes=[("C Header Files", "*.h")])
        if not filepath:
            return
            
        with open(filepath, 'w') as f:
            f.write("/* Filter Coefficients Generated by Filter Designer */\n\n")
            f.write(f"#define FILTER_ORDER {len(self.b)-1}\n\n")
            
            f.write("const double B_COEFFS[] = {\n")
            b_str = ", ".join([f"{val:.10e}" for val in self.b])
            f.write(f"    {b_str}\n")
            f.write("};\n\n")
            
            if len(self.a) > 1:
                f.write("const double A_COEFFS[] = {\n")
                a_str = ", ".join([f"{val:.10e}" for val in self.a])
                f.write(f"    {a_str}\n")
                f.write("};\n\n")

        messagebox.showinfo("Success", f"Coefficients saved to {filepath}")

if __name__ == "__main__":
    root = tk.Tk()
    app = FilterDesignerApp(root)
    root.mainloop()
