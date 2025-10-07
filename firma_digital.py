"""
App de Firmas Digitales con Detección de Manos
Autor: [Juan]
Fecha: [07/10/2025]
Licencia: MIT
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from tkinter import Tk, filedialog, simpledialog, messagebox
from datetime import datetime

# =============================================================================
# CONFIGURACIÓN INICIAL Y DEPENDENCIAS
# =============================================================================

# Configuración de MediaPipe para detección de manos
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # Solo detectar una mano
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

def mostrar_instrucciones_iniciales():
    """Muestra un cuadro de bienvenida con instrucciones y asegura que OpenCV tome el foco"""
    root = Tk()
    root.withdraw()
    
    # Centrar la ventana de instrucciones en la pantalla
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (400 // 2)
    y = (root.winfo_screenheight() // 2) - (300 // 2)
    root.geometry(f"+{x}+{y}")
    
    mensaje = """
BIENVENIDO/A A LA APLICACION DE FIRMAS DIGITALES

INSTRUCCIONES PRINCIPALES:

PARA DIBUJAR: Levante solo el DEDO INDICE
PARA BORRAR: Levante el PULGAR y el MENIQUE
PARA GUARDAR: Levante TODOS los dedos

CONSEJOS IMPORTANTES:

• LEA las instrucciones en la parte superior de la pantalla
• MUEVASE lentamente para mejor precision
• FIRME sobre la linea guia central
• Use movimientos suaves y continuos

Presione ACEPTAR cuando este listo/a para comenzar.
"""
    
    # Mostrar mensaje
    messagebox.showinfo("Instrucciones de Firma Digital", mensaje)
    
    # Cerrar completamente Tkinter
    root.destroy()
    
    # Preparar la ventana de OpenCV para que se abra correctamente
    print("Iniciando camara y ventana de firma...")
    
    # Crear una ventana temporal de OpenCV para forzar el foco
    temp_window = np.zeros((300, 500, 3), dtype=np.uint8)
    cv2.putText(temp_window, "Iniciando...", (150, 150), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    cv2.namedWindow("Firma Digital", cv2.WINDOW_NORMAL)
    cv2.imshow("Firma Digital", temp_window)
    cv2.waitKey(1)
    
    # Configurar la ventana para que esté en primer plano inicialmente
    cv2.setWindowProperty("Firma Digital", cv2.WND_PROP_TOPMOST, 1)
    cv2.waitKey(1)
    
    # Pequeña pausa para que el sistema operativo procese los cambios
    import time
    time.sleep(0.3)
    
    # Devolver el control al usuario (quitar "siempre encima")
    cv2.setWindowProperty("Firma Digital", cv2.WND_PROP_TOPMOST, 0)
    cv2.waitKey(1)


def guardar_firma(lienzo):
    """
    Guarda la firma digital en un archivo PNG con nombre personalizado por el usuario.
    
    Args:
        lienzo (numpy.ndarray): Imagen con la firma dibujada
    
    Returns:
        bool: True si se guardó correctamente, False si el usuario canceló
    """
    cv2.destroyAllWindows()  # Ocultar temporalmente la ventana de OpenCV
    
    root = Tk()
    root.withdraw()
    
    # Sugerir nombre por defecto con fecha y hora
    nombre_por_defecto = f"firma_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    nombre_archivo = simpledialog.askstring(
        "Guardar firma", 
        "Ingrese el nombre para guardar su firma:",
        initialvalue=nombre_por_defecto
    )
    
    if not nombre_archivo:  # Usuario canceló la operación
        root.destroy()
        return False
    
    # Asegurar que el archivo tenga extensión .png 
    if not nombre_archivo.lower().endswith('.png'):
        nombre_archivo += '.png'
    
    # Seleccionar carpeta destino
    directorio = filedialog.askdirectory(title="Seleccione la carpeta para guardar la firma")
    
    if not directorio:  # Usuario canceló la operación
        root.destroy()
        return False
    
    ruta_completa = os.path.join(directorio, nombre_archivo)
    
    try:
        # Crear imagen final con fondo blanco
        h, w = lienzo.shape[:2]
        imagen_final = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        # Extraer solo los píxeles de la firma (no blancos)
        mask = np.any(lienzo != [255, 255, 255], axis=-1)
        imagen_final[mask] = lienzo[mask]
        
        # Guardar la imagen
        cv2.imwrite(ruta_completa, imagen_final)
        print(f"Firma guardada exitosamente: {ruta_completa}")
        
        # Mostrar confirmación al usuario
        messagebox.showinfo("Firma Guardada", 
                           "Su firma se ha guardado correctamente como:\n" + nombre_archivo)
        
        root.destroy()
        return True
        
    except Exception as e:
        # Manejar errores durante el guardado
        messagebox.showerror("Error", "No se pudo guardar la firma:\n" + str(e))
        root.destroy()
        return False


def dedos_arriba(hand_landmarks, handedness_label):
    """
    Detecta qué dedos están levantados basándose en los landmarks de MediaPipe.
    
    Args:
        hand_landmarks: Landmarks de la mano detectada por MediaPipe
        handedness_label: "Left" o "Right" indicando la mano detectada
    
    Returns:
        list: Lista de 5 elementos [pulgar, índice, medio, anular, meñique] 
              donde 1 = dedo arriba, 0 = dedo abajo
    """
    dedos = []

    # Detección del pulgar (compara posición en eje X)
    if handedness_label == "Right":
        # Para mano derecha: pulgar arriba si está a la izquierda de la articulación
        dedos.append(1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0)
    else:
        # Para mano izquierda: pulgar arriba si está a la derecha de la articulación
        dedos.append(1 if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x else 0)

    def dedo_arriba(tip, pip):
        """
        Función auxiliar para detectar si un dedo está levantado.
        Compara la posición Y de la punta con la articulación PIP.
        """
        return 1 if (pip.y - tip.y) > 0.03 else 0

    # Detectar dedos índice, medio, anular y meñique
    dedos.append(dedo_arriba(hand_landmarks.landmark[8], hand_landmarks.landmark[6]))   # Índice
    dedos.append(dedo_arriba(hand_landmarks.landmark[12], hand_landmarks.landmark[10])) # Medio
    dedos.append(dedo_arriba(hand_landmarks.landmark[16], hand_landmarks.landmark[14])) # Anular
    dedos.append(dedo_arriba(hand_landmarks.landmark[20], hand_landmarks.landmark[18])) # Meñique

    return dedos


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """
    Función principal que ejecuta el bucle de la aplicación de firma digital.
    Maneja la captura de video, detección de manos, gestos y interfaz de usuario.
    """
    # Inicializar captura de video
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se pudo acceder a la camara")
        return

    # Mostrar instrucciones iniciales al usuario
    mostrar_instrucciones_iniciales()

    # Variables de estado de la aplicación
    canvas = None  # Lienzo para dibujar la firma
    prev_x, prev_y = 0, 0  # Posición anterior del dedo índice
    dibujando = False  # Estado de dibujo activo/inactivo
    color_firma = (0, 0, 0)  # Color negro para la firma

    # Mensaje de inicio en consola
    print("App de Firmas Digitales - INICIADA")
    print("=" * 50)
    print("INSTRUCCIONES DE USO:")
    print("1. Coloque su mano frente a la camara")
    print("2. Para DIBUJAR: Levante solo el DEDO INDICE")
    print("3. Para BORRAR: Levante el PULGAR y el MENIQUE")
    print("4. Para GUARDAR: Levante TODOS los dedos de la mano")
    print("5. Para SALIR: Presione la tecla ESC")
    print("=" * 50)

    # =========================================================================
    # BUCLE PRINCIPAL DE LA APLICACIÓN
    # =========================================================================
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: No se pudo leer el frame de la camara")
            break

        # Voltear frame horizontalmente para efecto espejo
        frame = cv2.flip(frame, 1)
        
        # Inicializar lienzo blanco en el primer frame
        if canvas is None:
            canvas = np.ones_like(frame) * 255

        # Procesar frame para detección de manos
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Variables para estado actual de la interfaz
        estado_actual = "ACERQUE SU MANO A LA CAMARA"
        color_estado = (0, 0, 255)  # Rojo por defecto

        # =====================================================================
        # DETECCIÓN DE MANOS Y GESTOS
        # =====================================================================
        if results.multi_hand_landmarks:
            for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, 
                                                     results.multi_handedness):
                label = hand_handedness.classification[0].label  # "Left" o "Right"
                dedos = dedos_arriba(hand_landmarks, label)
                
                h, w, _ = frame.shape
                
                # Obtener posición actual del dedo índice
                x = int(hand_landmarks.landmark[8].x * w)
                y = int(hand_landmarks.landmark[8].y * h)

                # =============================================================
                # INTERPRETACIÓN DE GESTOS
                # =============================================================
                
                # GESTO: GUARDAR - Todos los dedos arriba
                if sum(dedos) == 5:
                    estado_actual = "GUARDANDO FIRMA..."
                    color_estado = (0, 255, 255)  # Amarillo
                    if guardar_firma(canvas):
                        # Salir de la aplicación después de guardar
                        cap.release()
                        cv2.destroyAllWindows()
                        print("Programa finalizado correctamente")
                        return
                    else:
                        # Continuar si el usuario canceló el guardado
                        estado_actual = "Guardado cancelado - continúe firmando"
                        continue

                # GESTO: BORRAR - Pulgar y meñique arriba
                elif dedos[0] == 1 and dedos[4] == 1 and sum(dedos) == 2:
                    canvas[:] = 255  # Limpiar el lienzo (fondo blanco)
                    estado_actual = "FIRMA BORRADA - Puede comenzar de nuevo"
                    color_estado = (255, 0, 0)  # Azul
                    dibujando = False

                # GESTO: DIBUJAR - Solo índice arriba
                elif dedos[1] == 1 and sum(dedos) == 1:
                    estado_actual = "DIBUJANDO FIRMA..."
                    color_estado = (0, 255, 0)  # Verde
                    if not dibujando:
                        # Iniciar nuevo trazo
                        prev_x, prev_y = x, y
                        dibujando = True
                    else:
                        # Continuar trazo existente
                        cv2.line(canvas, (prev_x, prev_y), (x, y), color_firma, 3)
                        prev_x, prev_y = x, y
                else:
                    # Ningún gesto activo - resetear estado de dibujo
                    dibujando = False
                    estado_actual = "LEVANTE EL DEDO INDICE PARA DIBUJAR"
                    color_estado = (255, 255, 0)  # Amarillo

        else:
            # No se detectan manos - resetear estado
            dibujando = False

        # =====================================================================
        # INTERFAZ DE USUARIO
        # =====================================================================
        frame_con_fondo = frame.copy()
        h, w = frame.shape[:2]
        
        # Crear fondo blanco semitransparente para mejor visibilidad
        fondo_blanco = np.ones_like(frame) * 255
        frame_con_fondo = cv2.addWeighted(frame_con_fondo, 0.3, fondo_blanco, 0.7, 0)
        
        # ---------------------------------------------------------------------
        # PANEL DE INSTRUCCIONES SUPERIOR
        # ---------------------------------------------------------------------
        altura_panel = 160
        cv2.rectangle(frame_con_fondo, (0, 0), (w, altura_panel), (40, 40, 40), -1)
        
        # Título de la aplicación
        cv2.putText(frame_con_fondo, "FIRMA DIGITAL", (w//2 - 100, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Estado actual
        cv2.putText(frame_con_fondo, estado_actual, (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_estado, 2)
        
        # Instrucciones rápidas
        instrucciones = [
            "DIBUJAR: Levante solo el DEDO INDICE",
            "BORRAR: Levante PULGAR y MENIQUE",
            "GUARDAR: Levante TODOS los dedos",
            "SALIR: Presione tecla ESC"
        ]
        
        for i, instruccion in enumerate(instrucciones):
            cv2.putText(frame_con_fondo, instruccion, (10, 85 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # ---------------------------------------------------------------------
        # LÍNEA GUÍA PARA FIRMA
        # ---------------------------------------------------------------------
        linea_y = h // 2
        
        # Línea centrada al 80% del ancho
        margen_linea = int(w * 0.1)
        inicio_linea = margen_linea
        fin_linea = w - margen_linea
        
        cv2.line(frame_con_fondo, (inicio_linea, linea_y), (fin_linea, linea_y), 
                (100, 100, 100), 2)
        
        # Texto debajo de la línea guía
        texto_y = linea_y + 30
        cv2.putText(frame_con_fondo, "FIRME EN ESTA LINEA", (w//2-100, texto_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)
        
        # ---------------------------------------------------------------------
        # PIE DE PÁGINA INFORMATIVO
        # ---------------------------------------------------------------------
        cv2.putText(frame_con_fondo, "Mueva la mano lentamente para mejor precision", 
                    (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        
        # Combinar video con el lienzo de firma
        frame_final = cv2.addWeighted(frame_con_fondo, 0.5, canvas, 0.5, 0)

        # Mostrar ventana principal
        cv2.imshow("Firma Digital", frame_final)

        # Salir con tecla ESC
        if cv2.waitKey(1) & 0xFF == 27:
            print("Programa finalizado por el usuario (ESC)")
            break

    # =========================================================================
    # LIMPIEZA FINAL
    # =========================================================================
    cap.release()
    cv2.destroyAllWindows()


# =============================================================================
# EJECUCIÓN DEL PROGRAMA
# =============================================================================
if __name__ == "__main__":
    main()
