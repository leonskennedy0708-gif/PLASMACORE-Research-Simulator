from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_sparameters(measurement,outdir,dpi=250):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    f=measurement.frequency_Hz/1e9
    fig,ax=plt.subplots()
    ax.plot(f,20*np.log10(np.maximum(np.abs(measurement.s11),1e-15)),label="S11")
    ax.plot(f,20*np.log10(np.maximum(np.abs(measurement.s21),1e-15)),label="S21")
    ax.set(xlabel="Frequency (GHz)",ylabel="Magnitude (dB)",title="Simulated microwave response")
    ax.legend(); ax.grid(alpha=.25)
    p=out/"sparameters.png"; fig.savefig(p,dpi=dpi,bbox_inches="tight"); plt.close(fig); return p

def plot_density(field,outdir,dpi=250):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    R,Z=np.meshgrid(field.r_m*100,field.z_m*100,indexing="ij")
    fig,ax=plt.subplots()
    im=ax.contourf(R,Z,field.electron_density_m3/1e16,levels=25)
    fig.colorbar(im,ax=ax,label="Electron density (10^16 m^-3)")
    ax.set(xlabel="Radius (cm)",ylabel="Axial position (cm)",title="Illustrative simulated density profile")
    p=out/"density_profile.png"; fig.savefig(p,dpi=dpi,bbox_inches="tight"); plt.close(fig); return p

def plot_forecast(t,truth,measured,predicted,outdir,dpi=250):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots()
    ax.plot(t,truth,label="Synthetic truth"); ax.plot(t,measured,".",label="Synthetic measurements")
    ax.plot(t,predicted,"--",label="Forecast")
    ax.set(xlabel="Time (s)",ylabel="Density (m^-3)",title="Synthetic density forecast"); ax.legend()
    p=out/"forecast.png"; fig.savefig(p,dpi=dpi,bbox_inches="tight"); plt.close(fig); return p
