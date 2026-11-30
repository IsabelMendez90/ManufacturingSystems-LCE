"""English presentation copy of the author-confirmed BOM. The Spanish verified file remains the record."""
import csv, sys
src, dst = sys.argv[1:3]
MOD = {"Accionamiento": "Drives", "Bastidor": "Frame", "Estructura de ejes": "Axis structure", "Área de trabajo": "Work area",
       "Herramienta intercambiable (impresión de alimentos)": "Interchangeable tool head (food printing)",
       "Actuador lineal XN10-0040, eje Z (probable)": "Linear slide XN10-0040, Z axis",
       "Actuador lineal XN10-0060 (X o Y)": "Linear slide XN10-0060, X or Y axis",
       "Actuador lineal XN10-0060, eje inferior (X o Y)": "Linear slide XN10-0060, lower axis (X or Y)"}
VEL = " | Velmex XSlide serie XN10 (inferido de CAD Common)"
NAME = {"Acoplamiento o tuerca de husillo": "Lead-screw coupling or nut", "Base / carril de actuador lineal": "Linear slide base and rail",
        "Bloque extremo lado libre": "Idler-side end block", "Bloque extremo lado motor": "Motor-side end block",
        "Cama de trabajo 230x230 mm": "Work bed 230 x 230 mm", "Carro del actuador lineal": "Linear slide carriage",
        "Escuadra de unión para perfil 40x40 (Parker)": "Corner gusset for 40 x 40 profile (Parker)",
        "Escuadra soporte del eje vertical": "Vertical-axis support bracket", "Extrusor de pasta Zmorph": "Zmorph paste extruder",
        "Husillo de avance Ø9.5 mm (3/8 in)": "Lead screw, 9.5 mm (3/8 in)", "Husillo del extrusor de pasta": "Paste-extruder lead screw",
        "Motor brushless NEMA 23 de cuerpo corto": "Short-body NEMA 23 brushless motor",
        "Motor brushless NEMA 23, serie BLWS23 (modelo BLWS235D)": "NEMA 23 brushless motor, BLWS235D",
        "Patín o guía del carro": "Carriage guide", "Placa de extremo": "End plate", "Tuerca o rodamiento pequeño": "Small nut or bearing",
        "Perfil de aluminio 40x40 Bosch Rexroth 3 842 529 340, corte a medida": "Aluminum profile 40 x 40, Bosch Rexroth 3 842 529 340, cut to length",
        "Perfil de aluminio 40x80 soporte de actuador, corte a medida": "Aluminum profile 40 x 80, slide support, cut to length",
        "Placa de unión del eje inferior, espesor 2.2 mm": "Lower-axis joining plate, 2.2 mm",
        "Placa de unión entre actuadores verticales, espesor 3 mm": "Vertical-slide joining plate, 3 mm",
        "Placa porta motores, espesor 6.4 mm (1/4 in)": "Motor mounting plate, 6.4 mm (1/4 in)",
        "Soporte del cabezal extrusor": "Extruder head holder", "Tapa superior de la mesa 550x550 mm, espesor 3 mm": "Table top 550 x 550 mm, 3 mm",
        "": "Extruder motor"}
MAT = {"": "Not confirmed", "Aluminio": "Aluminum", "Aluminio 6063 anodizado": "Anodized aluminum 6063", "Aluminio fundido": "Cast aluminum",
       "Comercial": "Commercial component", "Lámina de aluminio": "Aluminum sheet", "Placa de aluminio": "Aluminum plate",
       "Según catálogo del proveedor (módulo Velmex XN10)": "Per supplier catalog (Velmex XN10 module)"}
MB = {"Comprado": "Purchased", "Comprado (módulo comercial)": "Purchased (commercial module)", "Comprado + corte": "Purchased stock, cut to length", "Fabricado": "Fabricated"}
PROC = {"Corte": "Cutting", "Corte a longitud y barrenado": "Cut to length and drilled", "Corte a longitud y maquinado de extremos": "Cut to length, end machining",
        "Corte láser o CNC + barrenado": "Laser or CNC cutting, drilled", "Corte láser o chorro de agua + barrenado": "Laser or waterjet cutting, drilled",
        "Maquinado CNC": "CNC machining", "Ninguno (catálogo)": "None (catalog item)"}
OPEN = {"ABIERTO. Grado del acero inoxidable sin confirmar; requisito de contacto con alimentos abierto.": "Stainless grade for food contact not yet confirmed",
        "ABIERTO. Tipo de motor del extrusor sin confirmar.": "Extruder motor type not yet confirmed", "": ""}
ROLE = {"Purchased": "Product Transfer", "Purchased (commercial module)": "Product Transfer",
        "Purchased stock, cut to length": "Product and Technology Transfer", "Fabricated": "Technology Transfer"}
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
out = []
for r in rows:
    vn = r["verified_name"]; supplier = vn.endswith(VEL); base = vn[:-len(VEL)] if supplier else vn
    mb = MB[r["verified_make_buy"]]
    out.append({"step_name": r["step_name"], "qty": r["qty"], "module": MOD[r["module"]],
                "name": NAME[base] + (" (Velmex XN10 slide)" if supplier else ""), "material": MAT[r["verified_material"]],
                "make_buy": mb, "typology_role": ROLE[mb], "process": PROC[r["verified_process"]],
                "documented_tolerance": "None documented" if r["critical_tolerance"] == "No documentada" else r["critical_tolerance"],
                "open_input": OPEN[r["notes"]], "bbox_L_mm": r["bbox_L_mm"], "bbox_W_mm": r["bbox_W_mm"], "bbox_H_mm": r["bbox_H_mm"],
                "volume_cm3": r["volume_cm3"]})
with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), "rows")
