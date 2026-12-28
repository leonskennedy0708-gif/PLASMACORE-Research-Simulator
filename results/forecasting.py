import numpy as np
from sklearn.ensemble import RandomForestRegressor

class KalmanDensityFilter:
    def __init__(self, initial_density_m3, process_noise=1e28, measurement_noise=1e30):
        self.x=np.array([float(initial_density_m3),0.0])
        self.P=np.diag([1e30,1e30])
        self.q, self.r=process_noise, measurement_noise
    def update(self, measured_density_m3, dt_s):
        if dt_s<=0 or measured_density_m3<=0: raise ValueError("Invalid filter input.")
        A=np.array([[1,dt_s],[0,1]],float); H=np.array([[1,0]],float)
        Q=np.diag([self.q*dt_s,self.q/max(dt_s,1e-12)])
        xp=A@self.x; Pp=A@self.P@A.T+Q
        S=H@Pp@H.T+self.r; K=Pp@H.T@np.linalg.inv(S)
        self.x=xp+(K@(np.array([measured_density_m3])-H@xp))
        self.P=(np.eye(2)-K@H)@Pp
        return {"density_m3":float(self.x[0]),"density_rate_m3_s":float(self.x[1]),
                "uncertainty_m3":float(np.sqrt(max(self.P[0,0],0)))}

class DensityForecaster:
    def __init__(self, random_seed=42):
        self.model=RandomForestRegressor(n_estimators=80,max_depth=5,random_state=random_seed)
        self.trained=False
    def train(self, history, window=5):
        h=np.asarray(history,float)
        if len(h)<=window+4 or np.any(h<=0): raise ValueError("Insufficient positive history.")
        X=np.array([h[i-window:i] for i in range(window,len(h))]); y=h[window:]
        self.model.fit(X,y); self.window=window; self.trained=True
    def predict(self, history, steps=1):
        if not self.trained: raise RuntimeError("Train model first.")
        h=list(np.asarray(history,float)); out=[]
        for _ in range(steps):
            p=max(0.0,float(self.model.predict([h[-self.window:]])[0]))
            out.append(p); h.append(p)
        return np.asarray(out)
