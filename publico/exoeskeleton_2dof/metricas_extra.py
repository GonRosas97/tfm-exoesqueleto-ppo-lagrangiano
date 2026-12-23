"""ISE, J2, par pico y % de episodios sin violación (ciclos 2 y 3)."""
import numpy as np

DT = 0.01   # paso de control [s]

class Extra:
    def __init__(self):
        self.ise, self.j2, self.pico = [], [], []
        self.ok_ventana, self.ok_todo = [], []

    def inicio(self):
        self.e, self.u, self.cv, self.ct = [], [], 0.0, 0.0

    def paso(self, e, tau, costo, en_ventana):
        self.ct += costo
        if en_ventana:
            self.e.append(e); self.u.append(tau); self.cv += costo

    def fin(self, term):
        self.ok_todo.append(not term and self.ct == 0)
        self.ok_ventana.append(not term and self.cv == 0)
        if self.u:
            self.pico.append(np.abs(self.u).max(axis=0))
        if not term:            # ISE y J2 solo con la ventana completa
            self.ise.append(np.sum(np.square(self.e), axis=0) * DT)
            self.j2.append(np.sum(np.square(self.u), axis=0) * DT)

    def imprimir(self):
        for nom, v in (("ISE [rad²·s]", self.ise), ("J2 [N²·m²·s]", self.j2)):
            if v:
                m = np.mean(v, axis=0)
                print(f"{nom} rodilla, tobillo: {m.round(4)}  suma: {m.sum():.4f}  ({len(v)} episodios completos)")
        if self.pico:
            p = np.array(self.pico)
            print("par pico [N·m] máx:", p.max(axis=0).round(3), " media por episodio:", p.mean(axis=0).round(3))
        print(f"episodios sin violación: ciclos 2-3 {100*np.mean(self.ok_ventana):.1f} %  | episodio completo {100*np.mean(self.ok_todo):.1f} %")
