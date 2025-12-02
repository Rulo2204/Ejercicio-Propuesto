import control as ct
import numpy as np
import matplotlib.pyplot as plt

T = 0.2         #Tiempo de muestreo
zeta = 0.5      #Factor de amortiguamiento
ts = 2          #Tiempo de asentamiento

wn = 4/(ts*zeta)                #frecuencia natural no amortiguada
wd = wn*np.sqrt(1-zeta ** 2)    #frecuencia natural amortiguada
ws = (2*np.pi)/T                #frecuencia de muestreo
sigma = wn*zeta
print("PARAMETROS:")
print(f" wn: {wn:.4f}")
print(f" wd: {wd:.4f}")
print(f" ws: {ws:.4f}")
print(f" σ: {sigma:.4f}")

Magnitud_Z = np.exp(-T*zeta * wn)
Rad_Z = T*wd
Deg_Z = np.degrees(Rad_Z)

print(f"|Z|: {Magnitud_Z:.4f}")
print(f" Angulo_Z: {Deg_Z:.4f}")

R_Punto = Magnitud_Z*np.cos(Rad_Z)
j_Punto = Magnitud_Z*np.sin(Rad_Z)
Z_deseado = R_Punto + 1j * j_Punto
print(f"Punto deseado: {Z_deseado:.4f}")


Gs = ct.tf([1], [1, 2, 0])
Gz = ct.sample_system(Gs, T, method='zoh')
print("Funcion G(s) discretizada multiplicada por el retenedor:")
print(Gz)

polos = ct.poles(Gz)
magnitudes_p = np.abs(polos)
ceros = ct.zeros(Gz)
magnitudes_c = np.abs(ceros)

print("Ceros de la funcion G(z):", ceros)
print("Polos de la funcion G(z):", polos)

angulos_polos_rad = np.angle(Z_deseado - polos)
angulos_polos_deg = np.degrees(angulos_polos_rad)
angulos_ceros_rad = np.angle(Z_deseado - ceros)
angulos_ceros_deg = np.degrees(angulos_ceros_rad)
print("Angulos:")
print("Polo (1):", angulos_polos_deg[0])
print("Polo (0.4493):", angulos_polos_deg[1])
print("Cero (-0.7668)",angulos_ceros_deg[0])

Cond_Ang = angulos_ceros_deg[0] - (angulos_polos_deg[0] + angulos_polos_deg[1])
print("Contribucion de angulo:", Cond_Ang)
deficiencia = -180 - Cond_Ang
print("Deficiencia angular:", deficiencia)

teta = angulos_polos_deg[1] - deficiencia
teta_rad = np.radians(teta)
polo_c = R_Punto - (j_Punto/ np.tan(teta_rad))
print(f"Polo del controlador: {polo_c:.4f}")
print(f"Cero del controlador: {magnitudes_p[1]:.4f}")

Gd = ct.tf([1, -magnitudes_p[1]], [1, -polo_c], T)
print("CONTROLADOR Gd:")
print(Gd)

Gz_Evaluado = ct.evalfr(Gz, Z_deseado)
Gd_Evaluado = ct.evalfr(Gd, Z_deseado)
mag_la = np.abs(Gz_Evaluado * Gd_Evaluado)
K = 1 / mag_la

print(f"GANANCIA:")
print(f"Ganancia K calculada: {K:.4f}")

Gd_final = K * Gd
print("Función de Transferencia Final del Controlador D(z):")
print(Gd_final)

Lazo_Cerrado = ct.feedback(Gz * Gd_final, 1)
Ganancia_CD = np.real(ct.evalfr(Lazo_Cerrado, 1))
Error_Escalon = 1 - Ganancia_CD

print(f"Ganancia en DC (z=1): {Ganancia_CD:.4f}")
print(f"Error ante escalón unitario: {Error_Escalon:.4f}")

z = ct.tf('z')
Termino_Kv = ((z - 1) / T) * Gz * Gd_final
Termino_Kv_Simplificado = ct.minreal(Termino_Kv, verbose=False)
Kv = np.real(ct.evalfr(Termino_Kv_Simplificado, 1))
print(f"Constante de error de velocidad estática (Kv): {Kv:.4f}")

#Grafica del lugar de las raices
fig, ax = plt.subplots(figsize=(7,7))
#Ejes
ax.axhline(0, color='black')
ax.axvline(0, color='black')
#Círculo unidad
theta = np.linspace(0, 2*np.pi, 400)
ax.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1)
#Círculo de radio |z| (magnitud calculada)
ax.plot(Magnitud_Z*np.cos(theta),
        Magnitud_Z*np.sin(theta),
        'gray', linestyle='--', label='|z| calculado')
#Polo calculado
ax.plot(R_Punto, j_Punto, 'rx', markersize=10, label='Polo calculado')
#Proyecciones
ax.plot([0, R_Punto], [0, j_Punto], 'r-', linewidth=1)
ax.plot([R_Punto, R_Punto], [0, j_Punto], 'k:')
ax.plot([0, R_Punto], [0, 0], 'k:')
#Ángulo
ang = np.linspace(0, Rad_Z, 100)
ax.plot(0.2*np.cos(ang), 0.2*np.sin(ang), 'r', linewidth=2)
ax.text(0.22*np.cos(Rad_Z/2), 0.22*np.sin(Rad_Z/2),
        f"{Deg_Z:.2f}°", color='red')
# --- Polos y ceros reales de G(z) ----
for p in polos:
    ax.plot(np.real(p), np.imag(p), 'bx', markersize=10, label='Polo de G(z)')

for z in ceros:
    ax.plot(np.real(z), np.imag(z), 'go', markersize=8, fillstyle='none', label='Cero de G(z)')

# --- Formato final ---
ax.set_aspect('equal')
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel("Re")
ax.set_ylabel("Im")
ax.set_title("Plano Z con círculo unidad, polos y ceros")
ax.grid(True)

plt.legend(loc='upper left')
plt.show()

t_sim = np.arange(0, 15, T)
t, y = ct.step_response(Lazo_Cerrado, t_sim)

plt.figure(figsize=(10, 6))
plt.step(t, y, where='post', color='blue', linewidth=1.5, label='Salida c(kT)')
plt.plot(t, y, 'bo', markersize=5, alpha=0.6)
plt.axhline(1, color='red', linestyle='--', linewidth=1, label='Referencia r(t)')

# Formato
plt.title(f"Respuesta al Escalón del Sistema Digital (K={K:.4f})")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.legend(loc='lower right')

#Mostrar métricas en la gráfica
info = ct.step_info(Lazo_Cerrado)
Mp = info['Overshoot']
ts_sim = info['SettlingTime']
texto_info = f"Sobreimpulso: {Mp:.2f}%\nT. Asentamiento: {ts_sim:.2f}s"
plt.text(t_sim[-1]*0.6, 0.2, texto_info,
         bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'))

plt.tight_layout()
plt.show()