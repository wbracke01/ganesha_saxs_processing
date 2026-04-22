import csv
import os

import matplotlib

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import periodictable as pt
import pretty_errors
from matplotlib.widgets import SpanSelector
from periodictable import xsf
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit as cf
import json
from datetime import datetime



def ito_contrast(tinfrac,bkg = None):


    bd = {'dmf':['C3H7NO',.944], 'hexane': ['C6H14',.661], 'toluene': ['C7H8',.867]}
    

    indium = 1-tinfrac
    tin = tinfrac
    ox = 3/2*indium+2*tin

    total = np.sum([indium,tin,ox])

    in_frac = indium/total
    sn_frac = tin/total
    o_frac = ox/total

    unit = f'In{in_frac}Sn{sn_frac}O{o_frac}'
    
    
   

    compound = pt.formula('In2O3')

    compound.density = 7.18

    nc_sld, mu = xsf.xray_sld(unit, density = 7.14, energy = 8.04)  #E10 / cm^2

    if bkg is not None:
        bkg_sld, mu = xsf.xray_sld(bd[bkg][0], density = bd[bkg][1], energy = 8.04) #E10/cm^2

        print(nc_sld-bkg_sld)
        return((nc_sld - bkg_sld)**2)

class fit_1D:
    def __init__(self, input_path,config = "default_config.json",**config_inputs):
        
        self.data = self.handle_input(input_path)
        self.config = self.load_config(config)
        self.data_folder_name = input_path.split('/')[-3]
        
        
        if "sample_name" in config_inputs:
            self.sample_name = config_inputs['sample_name']
        else:
            date = datetime.now().strftime("%Y%m%d")
            self.sample_name = f"{date}_sample"
            

        if "save_folder" in config_inputs:
            self.save_folder = config_inputs['save_folder']
            self.save = True
            self.setup_save_folder()
        else:
            self.save = False



        if config_inputs:
            config_statements = []
            for key, value in config_inputs.items():
                if key in self.config.keys():
                    orig = self.config[key]
                    self.config[key] = value
                    config_statements.append(f"{key}: {orig} --> {value}")
            [print(cs) for cs in config_statements]
        else:
            print('Using default reduction configuration')

        if self.config['fit_form_factor']:
            if self.save:
                self.init_fit_plot_folder = os.path.join(self.plot_path, 'init_form_fit')
                os.makedirs(self.init_fit_plot_folder, exist_ok=True)
                self.form_fit_plot_folder = os.path.join(self.plot_path, 'form_fit')
                os.makedirs(self.form_fit_plot_folder, exist_ok=True)
                self.form_fit_data_folder = os.path.join(self.data_path, 'form_fit')
                os.makedirs(self.form_fit_data_folder, exist_ok=True)
            for key, value in self.data.items():
                self.fit_form_single(key, value)

        if self.config['conc_est']:
            print(f'Estimating concentration with: {self.config["conc_est_params"]}')
            for key, value in self.data.items():
                self.calc_concentration_single(key, value)


    @staticmethod
    def load_config(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        return config
    
    def setup_save_folder(self):
        if self.save:
            
            os.makedirs(self.save_folder, exist_ok=True)

            self.data_path = os.path.join(self.save_folder, 'data')
            os.makedirs(self.data_path, exist_ok=True)

            self.plot_path = os.path.join(self.save_folder, 'plots')
            os.makedirs(self.plot_path, exist_ok=True)

            print(f"Results will be saved to: {self.save_folder}")
        else:
            print("No save folder specified. Results will not be saved.")
    
    def update_log(self):
        log_file = os.path.join(self.save_folder, 'fit_log.csv')
        
        entries = []
        for key, value in self.data.items():
            log_entry = {"Name": key, "D (nm)": f"{value['fit_params'][0]/5:.3f}", "sigma (nm)": f"{value['fit_params'][1]/5:.3f}", "scale": f"{value['fit_params'][2]:.3E}"}
            if self.config['conc_est']:
                log_entry.update({"v%": f"{value['volfrac']*100:.2f}%", "mass_conc (mg/mL)": f"{value['mass_conc']:.2f}", "num_density (cm^-3)": f"{value['num_density']:.2e}"})
            entries.append(log_entry)
        entries = sorted(entries, key=lambda x: x['Name'])
        df = pd.DataFrame(entries)
        columns = df.columns.tolist()
        
        with open(log_file, 'w') as f:
            
            f.write(f"Fit log for {self.sample_name}\n")
            f.write(f"Config -->\t")
            f.write(f"init_r_guess: {self.config['init_r_guess']} Å\t")
            if self.config['conc_est']:
                [f.write(f"{key}: {value}\t") for key, value in self.config['conc_est_params'].items()]
            f.write("\n")

            writer = csv.writer(f)
            writer.writerow(columns)
            f.close()

        df.to_csv(log_file, mode='a', sep=',', index=False, header=False)
        
        


    @staticmethod
    def handle_input(path):
        if os.path.isdir(path):
            print("Running batch processing on directory: ", path)
            files = [f for f in os.listdir(path) if f.endswith('.npy')]
            keys = [os.path.basename(f).split('.')[0] for f in files]
            data = [np.load(os.path.join(path, f)) for f in files]
            
            f_dict = {key: {'raw_data': data[i]} for i, key in enumerate(keys)}
            return f_dict
        
        elif os.path.isfile(path) and path.endswith('.npy'):
            print("Processing single file: ", path)
            key = os.path.basename(path).split('.')[0]
            data = np.load(path)
            return {key: {'raw_data': data}}
            
    @staticmethod
    def init_form_fit(q,r,scale):
        V = 4 / 3 * np.pi * r ** 3
        F = 3*(np.sin(q * r) - q * r * np.cos(q * r)) / (q * r) ** 3
        I = scale*np.abs(F)**2*V**2
        return I
    
    @staticmethod
    def form_fit_number(q, r_mean, sig, scale): 
        q = np.atleast_1d(q)
        # radius grid
        rmax = r_mean + 3.5 * sig
        rmin = r_mean - 3.5 * sig
        r_bins = np.linspace(rmin, rmax, 1000)
        r_bins = 0.5 * (r_bins[1:] + r_bins[:-1])
        delta_r = r_bins[1] - r_bins[0]

        # number-weighted Gaussian
        D_n = (1 / (sig * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((r_bins - r_mean) / sig) ** 2)

        # broadcasted q*r matrix (N_r, N_q)
        r_col = r_bins[:, None]
        q_row = q[None, :]
        qr = r_col * q_row

        # form factor, handle qr -> 0 limit (F -> 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            F = 3 * (np.sin(qr) - qr * np.cos(qr)) / (qr ** 3)
        F = np.where(np.isfinite(F), F, 1.0)

        # volumes (N_r,1) and assemble intensity contributions
        V = (4.0 / 3.0) * np.pi * (r_col ** 3)
        I_r = (np.abs(F) ** 2) * (V ** 2) * (D_n[:, None] * delta_r)

        # sum over radii and scale
        summation = scale*np.sum(I_r, axis=0)
        return summation

    def fit_form_single(self, key, value):


        q = value['raw_data'][0, :]
        I = value['raw_data'][1, :]
        Ie = value['raw_data'][2, :]
        
        clean_indx = np.isfinite(I) & np.isfinite(Ie)
        q = q[clean_indx]
        I = I[clean_indx]
        Ie = Ie[clean_indx]

        def onselect(xmin,xmax):
            plt.close()
        
        fig_select, ax_select = plt.subplots()
        ax_select.errorbar(q, I, yerr=Ie, fmt='o', markersize=4, label='Data')
        ax_select.set_xscale('log')
        ax_select.set_yscale('log')
        ax_select.set_xlabel('q (1/A)')
        ax_select.set_ylabel('Intensity (a.u.)')
        ax_select.set_title(f'Click and drag to select fit range for {key}')

        span = SpanSelector(ax_select, onselect, 'horizontal', useblit=True, props=dict(alpha=0.5, facecolor='red'))
        
        plt.show()
        
        q1, q2 = span.extents

        fit_indx = (q >= q1) & (q <= q2)
        q_fit = q[fit_indx]
        I_fit = I[fit_indx]
        Ie_fit = Ie[fit_indx]

        pi0 = [self.config['init_r_guess'], 1e-5]

        pi, ci = cf(self.init_form_fit, q, I, p0=pi0, bounds = ([10, 0], [500, 100]), sigma = Ie, absolute_sigma = True)

        r_i = pi[0]
        scale_i = pi[1]
        

        p,c = cf(self.form_fit_number, q_fit, I_fit, p0=[r_i, 0.1*r_i, scale_i], bounds=([0, 0, 0], [np.inf, np.inf, np.inf]), sigma = Ie_fit, absolute_sigma = True)

        form_I = self.form_fit_number(q, *p)

        single_fit ={key: {'q': q, 'I': I, 'Ie': Ie, 'fit_params': p, 'form_fit': form_I, 'fit_range': (q1, q2)}}

        

        self.data[key].update({'q': q, 'I': I, 'Ie': Ie, 'fit_params': p, 'form_fit': form_I, 'fit_range': (q1, q2)})
        fig, ax = plt.subplots()
        ax.set_title(f'Form Factor Fit for {key}')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.errorbar(q, I, yerr=Ie, fmt='o', markersize=4, markerfacecolor = 'none', label=key, zorder = 1)
        ax.plot(q, self.init_form_fit(q, *pi), color='green', ls = '--', label = f'Initial Fit: r={pi[0]:.1f} Å', zorder = 2)
        ax.plot(q, form_I, color='red', ls = '--', label = f'Form Fit: r={p[0]:.1f} Å, $\\sigma$={p[1]:.1f} Å, scale={p[2]:.2E}', zorder = 3)

        ax.axvline(x=q1, ymin=min(I), ymax=max(I), color='red', alpha=0.3)
        ax.axvline(x=q2, ymin=min(I), ymax=max(I), color='red', alpha=0.3)
        ax.legend(fontsize = 8, frameon=False)

        if self.save:
            init_fit_file = os.path.join(self.init_fit_plot_folder, f'{key}_init_form_fit.png')
            fig.savefig(init_fit_file)

            form_data_file = os.path.join(self.form_fit_data_folder, f'{key}_form_fit_data.csv')
            header = (f'R (Å): {p[0]:.1f}\t'
                      f'sigma (Å): {p[1]:.1f}\t'
                      f'scale: {p[2]:.2E}\n')
            
            
            df = pd.DataFrame({'q (1/A)': q, 'I (a.u.)': I, 'Ie (a.u.)': Ie, 'Form Fit (a.u.)': form_I})

            with open(form_data_file, 'w') as f:
                f.write(header)
                df.to_csv(f, sep=',', mode = 'a',index=False, columns=['q (1/A)', 'I (a.u.)', 'Ie (a.u.)', 'Form Fit (a.u.)'])
                f.close()

            

        plt.close('all')

        return single_fit

    def structure_factor(self):
        if self.config['fit_form_factor'] == False:
            print('Structure factor calculation requires form factor fit. Please enable fit_form_factor in config.')
            return

        for key, value in self.data.items():
            q = value['q']
            I = value['I']
            Ie = value['Ie']
            form_I = value['form_fit']

            S_q = I/form_I

            self.data[key].update({'S_q': S_q})

    def calc_concentration_single(self, key, value):
        
        params = self.config['conc_est_params']
        tin_frac = params['tin_frac']
        bkg = params['bkg']
        cap_thickness = params['cap_thickness']

        ito_density = 7140 # mg/mL

        rho_squared = ito_contrast(tin_frac, bkg)*1E20 # cm^-4
        r_a = value['fit_params'][0] #A
        r_cm = r_a*(1E-10/1E-2)
        v_p = 4/3*np.pi*r_cm**3 # cm^3

        cap_thickness = cap_thickness # cm

        q_gun = np.logspace(-5,-3,100)
        I_gun = self.form_fit_number(q_gun,*value['fit_params']) 
        

        r_g = np.sqrt(3/5)*r_a #A

        def guinier(q,I0):
            return I0 * np.exp(-q ** 2 * (r_g ** 2 / 3))
        
        p, cov = cf(guinier,q_gun,I_gun)
        I0 = p[0]/cap_thickness #adjust for thickness in cm
    
        num_density = I0/(v_p**2*rho_squared)
        volfrac = num_density * v_p

        mass_conc = ito_density * volfrac

        
        self.data[key].update({'volfrac': volfrac, 'mass_conc': mass_conc, 'num_density': num_density})
        print(f"{key}--> v%: {volfrac*100:.2f}%, m: {mass_conc:.2f} mg/mL, n: {num_density:.2e} cm^-3")

        return {"volfrac": volfrac, "mass_conc": mass_conc, "num_density": num_density}
    
    def plot_form_fit(self, batch = False):


        cmap = matplotlib.colormaps['tab20']
        
        if batch:
            fig, ax = plt.subplots()
            filename = os.path.join(self.form_fit_plot_folder, f'batch_{self.data_folder_name}.png')    
            

        for i, (key, value) in enumerate(self.data.items()):
            q = value['q']
            I = value['I']
            Ie = value['Ie']
            form_I = value['form_fit']
            q1, q2 = value['fit_range']
            r, sig, scale = value['fit_params']

            if self.config['conc_est']:
                fit_statement = (f"{key}\n"
                                 f"D: {r/5:.3f} nm, $\\sigma$: {sig/5:.3f} nm\n"
                                f"m: {value['mass_conc']:.2f} mg/mL\n")
            else:
                fit_statement = f"{key}\nD: {r/5:.3f} nm, $\\sigma$: {sig/5:.3f} nm"


            if not batch:
                fig, ax = plt.subplots()
                filename = os.path.join(self.form_fit_plot_folder, f'{key}_form_fit.png')
            ax.errorbar(q, I, yerr=Ie, fmt='o', color = cmap(i), markersize=6, markerfacecolor = 'none', label=fit_statement, zorder = 1)
            ax.plot(q, form_I, ls = '--', zorder = 3, color = 'black')
            ax.axvline(x=q1, ymin=min(I), ymax=max(I), alpha=0.3, zorder = 2, color = cmap(i))
            ax.axvline(x=q2, ymin=min(I), ymax=max(I), alpha=0.3, zorder = 2, color = cmap(i))
            
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('q (1/A)')
            ax.set_ylabel('Intensity (a.u.)')
            ax.legend(fontsize = 8, frameon=False)

            if not batch and self.save:
                fig.savefig(filename)
        if batch and self.save:
            fig.savefig(filename)



    def plot_structure_factor(self, batch = False):
        cmap = matplotlib.colormaps['tab20']
        if batch:
            fig, ax = plt.subplots(subplot_kw = {"ylim":(0,3)})

        for i, (key, value) in enumerate(self.data.items()):
            q = value['q']
            S_q = value['S_q']

            if not batch:
                fig, ax = plt.subplots()
            ax.plot(q, S_q, label=key, ls = '', marker = 'o', markersize = 4, color = cmap(i))
            
            ax.set_xscale('log')
            ax.set_xlabel('q (1/A)')
            ax.set_ylabel('S(q)')
            ax.set_title(f'Structure Factor for {key}')
            ax.legend()

    def b2(self, ref_indx_and_conc = 0, b2_concs = None, title = None):
        def b2_quadratic(q,s0,n):
            return s0+n*q**2
        
        ref_indx = ref_indx_and_conc
        ref_conc0 = b2_concs[ref_indx]
        b2_dict = {}
        for key, value in self.data.items():
            b2_dict[key] = {}
            
            q = value['raw_data'][0, :]
            I = value['raw_data'][1, :]
            Ie = value['raw_data'][2, :]

            clean_indx = np.isfinite(I)
            q = q[clean_indx]
            I = I[clean_indx]
            Ie = Ie[clean_indx]
            avg_I = np.mean(I)

            b2_dict[key]['q'] = q
            b2_dict[key]['I'] = I
            b2_dict[key]['Ie'] = Ie
            b2_dict[key]['avg_I'] = avg_I
        
        b2_sorted = dict(sorted(b2_dict.items(), key=lambda item: item[1]['avg_I']))


        key_ref = list(b2_sorted.keys())[ref_indx]
        value_ref = self.data[key_ref]

        
        fit_ref = self.fit_form_single(key_ref, value_ref)
        conc_ref = self.calc_concentration_single(key_ref, value_ref)


        

        fig_ref, ax_ref = plt.subplots( subplot_kw = {"yscale":'log', "xscale":'log', "xlabel": "q (1/A)",
                                                    "ylabel": "Intensity (a.u.)",
                                                    "title": f"Reference Fit for {key_ref} assumed {ref_conc0} mg/mL"})
        q_ref = fit_ref[key_ref]['q']
        I_ref = fit_ref[key_ref]['I']
        I_form_ref = fit_ref[key_ref]['form_fit']
        I_form_ref_params = fit_ref[key_ref]['fit_params']
        r_ref = I_form_ref_params[0]

        if b2_concs is not None:
            ref_conc0 = b2_concs[ref_indx]

            for i, key in enumerate(b2_sorted.keys()):
                
                factor = ref_conc0/conc_ref['mass_conc']
                ref_factor = b2_concs[i]/b2_concs[ref_indx]
                b2_sorted[key]['ref_factor'] = ref_factor
                b2_sorted[key]['conc0'] = b2_concs[i]*factor
                b2_sorted[key]['volfrac0'] = b2_sorted[key]['conc0']/7140
                r_ref_cm = r_ref*1E-8
                Vp = 4/3*np.pi*(r_ref_cm)**3
                b2_sorted[key]['num_density0'] = b2_sorted[key]['conc0']/(Vp*7140) #/cm^-3

        fit_label = (f"D: {value_ref['fit_params'][0]/5:.1f} nm, $\\sigma$: {value_ref['fit_params'][1]/5:.1f} nm\n"
                     f"v%: {conc_ref['volfrac']*100:.2f}\n"
                     f"m: {conc_ref['mass_conc']:.2f} mg/mL\n"
                     f"$\\rho_n$: {conc_ref['num_density']:.2e} $cm^{{-3}}$")
        
        ax_ref.plot(q_ref, I_ref, ls = '', marker = 'o', markersize = 4)
        ax_ref.plot(q_ref, I_form_ref, label=fit_label, color='red', ls = '--')
        ax_ref.legend()
        ax_ref.set_xscale('log')

        def b2_select(xmin,xmax):
            plt.close("all")
        

        fig_I, ax_I = plt.subplots(subplot_kw={"yscale":'log', "xscale":'log', "xlabel": "q (1/A)",
                                                    "ylabel": "Intensity (a.u.)"})
        fig_norm, ax_norm = plt.subplots(subplot_kw={"yscale":'log', "xscale":'log', "xlabel": "q (1/A)",
                                                    "ylabel": "I/I_form_ref", "title": "Select flat region for B2 analysis"})

        for key, value in b2_sorted.items():
            q = value['q']
            I = value['I']
            Ie = value['Ie']
            avg_I = value['avg_I']
            form_for_norm = self.form_fit_number(q, *I_form_ref_params)
            I_norm = I/form_for_norm
            
            
            

            ax_I.errorbar(q, I, yerr=Ie, fmt='o', markersize=4, markerfacecolor = 'none', label=f'{key} (avg I: {avg_I:.2f})')
            ax_norm.errorbar(q, I_norm, yerr=Ie/form_for_norm, fmt='o', markersize=4, markerfacecolor = 'none', label=f'{key} (avg I: {avg_I:.2f})')
        
        span_b2 = SpanSelector(ax_norm, b2_select, 'horizontal', useblit=True, props=dict(alpha=0.5, facecolor='red'))
        plt.show()

        q_min = span_b2.extents[0]
        q_max = span_b2.extents[1]
        

        # get max for b2_fitting
        for key, value in b2_sorted.items():
            fig_b2_range, ax_b2_range = plt.subplots(subplot_kw={"xscale": "log","xlabel": "q (1/A)", "ylabel": "S(q)", "title": f"Select max q for B2 fit for {key}"})
            q = value['q']
            xlims = (q[0], 3/r_ref)
            ax_b2_range.set_xlim(xlims)
            ax_b2_range.set_ylim(0,1.5)

            I = value['I']
            Ie = value['Ie']
            avg_I = value['avg_I']
            norm_regime = (q >= q_min) & (q <= q_max)
            q_norm = q[norm_regime]
            I_norm = I[norm_regime]

            scalar = np.mean(I_norm/self.form_fit_number(q_norm, *I_form_ref_params))
            
            b2_dict[key]['scalar'] = scalar
            s = I/self.form_fit_number(q, *I_form_ref_params)/scalar
            s_error = Ie/self.form_fit_number(q, *I_form_ref_params)/scalar
            b2_dict[key]['I_norm'] = I_norm
            b2_dict[key]['s'] = s
            b2_dict[key]['s_error'] = s_error

            clicked_x = []
            def onclick(event):
                if event.inaxes == ax_b2_range:
                    clicked_x.append(event.xdata)
                    
                    plt.close()

            ax_b2_range.plot(q, s, 'o', label=f'{key} (I/form/scalar)')

            cid = fig_b2_range.canvas.mpl_connect('button_press_event', onclick)
            plt.show()
            clicked_x = clicked_x[0]
            
            b2_dict[key]['b2_max_q'] = clicked_x
            

            q_fit = q[q <= clicked_x]
            s_fit = s[q <= clicked_x]
            s_fit_error = s_error[q <= clicked_x]
            b2_dict[key]['b2_fit_q'] = q_fit
            

            p_b2, c_b2 = cf(b2_quadratic, q_fit, s_fit, p0=[1, 0], bounds=([0, -np.inf], [np.inf, np.inf]), sigma = s_fit_error)
            
            b2_dict[key]['b2_fit_params'] = p_b2
            b2_dict[key]['b2_fit_errors'] = 1.96*np.sqrt(np.diag(c_b2))

        fig_b2_struct, ax_b2_struct = plt.subplots(subplot_kw={"xscale": "log","ylim": (0, 1.5), "xlabel": "q (1/A)", "ylabel": "S(q)"})
        if title is not None:
            ax_b2_struct.set_title(title)


        colors = matplotlib.colors.LinearSegmentedColormap.from_list("b2_colors", ['gray','blue'], N=len(b2_sorted))
        for i,(key, value) in enumerate(b2_sorted.items()):
            q = value['q']
            s = b2_dict[key]['s']
            s_error = b2_dict[key]['s_error']
            ax_b2_struct.plot(q, s, 'o', label=f"{b2_concs[i]} mg/mL", alpha = 0.5)

            q_b2_fit = b2_dict[key]['b2_fit_q']
            s_b2_fit = b2_quadratic(q_b2_fit, *b2_dict[key]['b2_fit_params'])
            ax_b2_struct.plot(q_b2_fit, s_b2_fit, ls = '--', color = 'black')
        ax_b2_struct.legend()

        fig_b2_fit, ax_b2_fit = plt.subplots(subplot_kw={"xscale": "linear", "xlabel": "$nm^{{-3}}$", "ylabel": "$\\frac{{1}}{{S(0)}}-1$", "title": f"B2 Fit for {key}"})
        if title is not None:
            ax_b2_fit.set_title(title)
            
        num_densities = [b2_dict[key]['num_density0']* (1e-9/1e-2)**3 for key in b2_sorted.keys()] #/nm^-3
        S0s = np.array([b2_dict[key]['b2_fit_params'][0] for key in b2_sorted.keys()])
        S0s_errors = np.array([b2_dict[key]['b2_fit_errors'][0] for key in b2_sorted.keys()])
        b2_y = 1/S0s -1

        b2_y_errors = S0s_errors/(S0s**2)

        r_g = np.sqrt(3/5)*r_ref/10 #nm
        b2_hs = 16/3*np.pi*r_g**3 #/nm^3

        def b2_fit_func(c, m,b):
            return m*c+b
        
        p_b2_conc, c_b2_conc = cf(b2_fit_func, num_densities, b2_y)
        b2_conc_errors = 1.96*np.sqrt(np.diag(c_b2_conc))
        fit_c = np.linspace(0, max(num_densities), 100)
        b2_y_fit = b2_fit_func(fit_c, *p_b2_conc)

        ax_b2_fit.errorbar(num_densities, b2_y, yerr=b2_y_errors, fmt='o', label='Data')
        ax_b2_fit.plot(fit_c, b2_y_fit, ls = '--', color = 'red')
        ax_b2_fit.set_ylim(0, max(b2_y)*1.1)
    


def main():
    data_path = '/Users/brackw/Library/CloudStorage/Dropbox-UniversityofMichigan/Will Brackett/Research/SAXS_data/B2_charge_size_series/20nm'
    data_path = '/Users/brackw/Library/CloudStorage/Dropbox-UniversityofMichigan/Will Brackett/Research/SAXS_data/20260304_WB50_AB68/2026-02-26 WB50 AB68/npy/bkg_sub'
    data_path = '/Users/brackw/Library/CloudStorage/Dropbox-UniversityofMichigan/Will Brackett/Research/SAXS_data/20260327_Conc_test/npy/bkg_sub'
    # data_path = '/Users/brackw/Library/CloudStorage/Dropbox-UniversityofMichigan/Will Brackett/Research/SAXS_data/20251127_APS_final/npy/bkg_sub/working_stock'
    fit = fit_1D(data_path,config = "default_config.json", save_folder = 'saxs_test',conc_est = True)
    fit.plot_form_fit(batch=False)
    # fit.structure_factor()
    # fit.plot_structure_factor(batch = True)
    fit.update_log()
    # b2_concs_20 =[1,5,10,15,20,50,100,150,200,250]
    # b2_concs_17 = [5,50,100,150,200,250]
    # b2_concs_10 = [0.5,1,5,10,15,20,50,100,150,200,250]
    # fit.b2(ref_indx_and_conc = 2, b2_concs = b2_concs_10, title = "20nm B2 Fit")

    plt.show()


if __name__ == "__main__":
    ## Set up plot style
    matplotlib.style.use('/Users/brackw/Library/CloudStorage/Dropbox-UniversityofMichigan/Will Brackett/Python_projects/Readable_style.txt')
    plot_params = {
        'axes.linewidth': 1.5,
        'xtick.direction': 'in',
        'xtick.minor.width': 1.2,
        'xtick.major.width': 2,
        'ytick.direction': 'in',
        'ytick.minor.width': 1.2,
        'ytick.major.width': 2,
        'xtick.major.size': 10,
        'xtick.minor.size': 5,
        'ytick.major.size': 10,
        'ytick.minor.size': 5,
        'savefig.format': '.png',
        'figure.figsize': (10, 7),
        'savefig.bbox': 'tight',
        'savefig.dpi': 600,

    }
    matplotlib.rcParams.update(plot_params)

    main()