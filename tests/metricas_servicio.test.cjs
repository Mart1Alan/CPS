const test = require('node:test');
const assert = require('node:assert/strict');
const { MedicionServicio } = require('../src/metricas_servicio.js');
let contadorMuestras = 0;
const estado = (extra = {}) => ({ ultima_muestra: { id: "m-" + (++contadorMuestras) }, adquisiciones: [], estado: 'en_curso', velocidad: 1, corrida_id: 1, edad_muestra_ms: 100, analisis: [], ...extra });

test('requiere una corrida activa y comienza sin resultados', () => {
  const m = new MedicionServicio(() => 0);
  assert.ok(m.informe().kpis.every(k => k.valor === null && k.cumple === null));
  assert.throws(() => m.iniciar(estado({ estado: 'pausada' })));
  m.iniciar(estado());
  assert.throws(() => m.iniciar(estado()));
});

test('registra fallos e intervalos reales; una medicion corta sigue pendiente', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  ahora = 1000;
  m.registrar(true, estado(), 20);
  ahora = 4000;
  m.registrar(false, null, 3000);
  ahora = 5000;
  m.registrar(true, estado(), 30);
  m.detener();
  const r = m.informe();
  assert.equal(r.sondeos_fallidos, 1);
  assert.ok(Math.abs(r.kpis[0].valor - 200 / 3) < 1e-10);
  assert.equal(r.kpis[1].valor, 4000);
  assert.equal(r.kpis[2].valor, 130);
  assert.equal(r.estado, 'parcial');
  assert.ok(r.kpis.every(k => k.cumple === null));
});

test('deduplica analisis y excluye los anteriores al ensayo', () => {
  const viejo = { id: 'a:1', velocidad: 1, latencia_ms: 999 };
  const nuevo = { id: 'a:2', velocidad: 1, latencia_ms: 12 };
  const reiniciado = { id: 'b:1', velocidad: 1, latencia_ms: 15 };
  const m = new MedicionServicio(() => 1000);
  m.iniciar(estado({ analisis: [viejo] }));
  m.registrar(true, estado({ analisis: [viejo, nuevo] }), 20);
  m.registrar(true, estado({ analisis: [viejo, nuevo] }), 20);
  m.registrar(true, estado({ analisis: [reiniciado], estado: 'pausada' }), 20);
  const r = m.informe();
  assert.equal(r.analisis.length, 2);
  assert.equal(r.kpis[3].valor, 15);
  assert.equal(r.kpis[2].n, 2);
});

test('evalua solo al finalizar al menos 30 minutos reales', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  for (let i = 1; i <= 1800; i++) {
    ahora = i * 1000;
    m.registrar(true, estado({ analisis: [{ id: 'a:1', velocidad: 1, latencia_ms: 20 }] }), 10);
  }
  assert.ok(m.informe().kpis.every(k => k.cumple === null));
  m.detener();
  const r = m.informe();
  assert.equal(r.estado, 'completo');
  assert.equal(r.duracion_real_s, 1800);
  assert.ok(r.kpis.every(k => k.cumple === true));
  assert.match(m.csv(), /Disponibilidad observada/);
  ahora = 2000000;
  assert.equal(m.informe().duracion_real_s, 1800);
});

test('un cambio a demostracion invalida la evaluacion', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  ahora = 1000;
  m.registrar(true, estado({ velocidad: 30 }), 10);
  ahora = 1800000;
  m.detener();
  const r = m.informe();
  assert.equal(r.modo_1x, false);
  assert.equal(r.estado, 'parcial');
  assert.ok(r.kpis.every(k => k.cumple === null));
});

test('un ensayo completo conserva incumplimientos observados', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  for (let i = 1; i <= 2000; i++) {
    ahora = i * 1000;
    m.registrar(i > 100, i > 100 ? estado({ edad_muestra_ms: 2500,
      analisis: [{ id: 'a:1', velocidad: 1, latencia_ms: 700 }] }) : null, 20);
  }
  m.detener();
  const r = m.informe();
  assert.equal(r.estado, 'completo');
  assert.ok(r.kpis.every(k => k.cumple === false));
});

test('30 minutos de panel sin adquisicion no completan el ensayo', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  for (let i = 1; i <= 1800; i++) {
    ahora = i * 1000;
    m.registrar(true, estado({ estado: 'pausada' }), 10);
  }
  m.detener();
  const r = m.informe();
  assert.equal(r.duracion_real_s, 1800);
  assert.equal(r.adquisicion_activa_s, 0);
  assert.equal(r.estado, 'parcial');
  assert.ok(r.kpis.every(k => k.cumple === null));
});

test('permite iniciar pruebas aceleradas sin convertir tiempos reales', () => {
  for (const velocidad of [10, 30]) {
    let ahora = 0;
    const m = new MedicionServicio(() => ahora);
    m.iniciar(estado({ velocidad }));
    ahora = 1000;
    m.registrar(true, estado({ velocidad, analisis: [{ id: 'carga:1', velocidad, latencia_ms: 220 }] }), 10);
    ahora = 40000;
    m.detener();
    const r = m.informe();
    assert.equal(r.duracion_real_s, 40);
    assert.equal(r.tipo_ensayo, 'acelerado');
    assert.deepEqual(r.velocidades_observadas, [velocidad]);
    assert.equal(r.kpis[1].valor, 1000);
    assert.equal(r.kpis[3].valor, 220);
    assert.equal(r.kpis[2].valor, null);
    assert.ok(r.kpis.every(k => k.cumple === null));
  }
});

test('una muestra repetida no se cuenta como nueva recepcion', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  ahora = 1000;
  m.registrar(true, estado({ ultima_muestra: { id: 'unica' }, edad_muestra_ms: 100,
    adquisiciones: [{ id: 'unica', periodo_real_ms: 2001 }] }), 10);
  ahora = 2000;
  m.registrar(true, estado({ ultima_muestra: { id: 'unica' }, edad_muestra_ms: 1100,
    adquisiciones: [{ id: 'unica', periodo_real_ms: 2001 }] }), 10);
  const r = m.informe();
  assert.equal(r.kpis[2].n, 1);
  assert.equal(r.kpis[2].valor, 110);
  assert.equal(r.periodos_adquisicion.mediana_ms, 2001);
  assert.equal(r.muestras.length, 1);
});

test('recupera un ensayo activo como interrumpido sin inventar tiempo observado', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  ahora = 1000;
  m.registrar(true, estado(), 10);
  const copia = JSON.parse(JSON.stringify(m.serializar()));
  ahora = 50000;
  const recuperada = new MedicionServicio(() => ahora);
  assert.equal(recuperada.restaurar(copia), true);
  assert.equal(recuperada.activa, false);
  let r = recuperada.informe();
  assert.equal(r.estado, 'interrumpido');
  assert.equal(r.duracion_real_s, 1);
  assert.equal(r.sondeos.length, 1);
  ahora = 90000;
  assert.equal(recuperada.informe().duracion_real_s, 1);
  assert.ok(r.kpis.every(k => k.cumple === null));
  assert.match(recuperada.csv(), /interrumpido/);
});

test('recupera un ensayo finalizado y rechaza copias malformadas', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  m.iniciar(estado());
  ahora = 1000;
  m.registrar(true, estado(), 10);
  m.detener();
  const recuperada = new MedicionServicio(() => 100000);
  assert.equal(recuperada.restaurar({ version: 1, id: '../mal' }), false);
  assert.equal(recuperada.restaurar(m.serializar()), true);
  assert.equal(recuperada.informe().estado, 'parcial');
  assert.equal(recuperada.informe().sondeos.length, 1);
});

test('el seguimiento empieza solo con la corrida y se limpia incluso si el numero no cambia', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'primera', estado: 'lista' });
  m.sincronizar(s);
  assert.equal(m.inicio, null);
  m.sincronizar({ ...s, estado: 'en_curso' });
  ahora = 1000;
  m.sincronizar({ ...s, estado: 'en_curso' }, 10);
  assert.equal(m.informe().sondeos.length, 1);
  const cambio = m.sincronizar({ ...s, ejecucion_id: 'segunda' });
  assert.equal(cambio.anterior.informe.sondeos.length, 1);
  assert.equal(cambio.anterior.activa, false);
  assert.equal(cambio.anterior.informe.estado, 'interrumpido');
  assert.equal(m.informe().duracion_real_s, 0);
  assert.equal(m.informe().sondeos.length, 0);
  assert.ok(m.informe().kpis.every(k => k.valor === null));
  assert.equal(m.informe().ejecucion_id, 'segunda');
});

test('la pausa congela el tiempo y no se convierte en retraso del panel al continuar', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'pausable' });
  m.sincronizar(s);
  ahora = 1000;
  m.sincronizar(s, 10);
  m.sincronizar({ ...s, estado: 'pausada' });
  ahora = 100000;
  m.sincronizar({ ...s, estado: 'pausada' }, 10);
  assert.equal(m.informe().duracion_real_s, 1);
  assert.equal(m.informe().sondeos.length, 1);
  assert.equal(m.informe().estado, 'pausado');
  m.sincronizar(s);
  ahora = 101000;
  m.sincronizar(s, 10);
  assert.equal(m.informe().duracion_real_s, 2);
  assert.equal(m.informe().adquisicion_activa_s, 2);
  assert.equal(m.informe().kpis[1].valor, 1000);
});

test('el final real detiene el tiempo aunque el navegador observe el resultado mucho despues', () => {
  let ahora = 0;
  const base = Date.parse('2026-12-08T10:00:00Z');
  const m = new MedicionServicio(() => ahora, () => new Date(base + ahora).toISOString());
  const s = estado({ ejecucion_id: 'terminable' });
  m.sincronizar(s);
  ahora = 1000;
  m.sincronizar(s, 10);
  ahora = 3600000;
  m.sincronizar({ ...s, estado: 'finalizada', finalizada_en: new Date(base + 1200000).toISOString() }, 10);
  assert.equal(m.informe().duracion_real_s, 1200);
  assert.equal(m.activa, false);
  const cantidad = m.informe().sondeos.length;
  ahora = 7200000;
  m.sincronizar({ ...s, estado: 'finalizada' }, 10);
  assert.equal(m.informe().duracion_real_s, 1200);
  assert.equal(m.informe().sondeos.length, cantidad);
  assert.equal(m.informe().estado, 'parcial');
});

test('un fallo de conexion queda registrado dentro del seguimiento automatico', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'con-fallo' });
  m.sincronizar(s);
  ahora = 1000;
  m.registrar(false, null, 3000);
  ahora = 2000;
  m.sincronizar(s, 10);
  assert.equal(m.informe().sondeos_fallidos, 1);
  assert.equal(m.informe().kpis[0].valor, 50);
});

test('recuperar la misma corrida conserva el ensayo interrumpido y otra corrida lo limpia', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'recuperable' });
  m.sincronizar(s);
  ahora = 1000;
  m.sincronizar(s, 10);
  const recuperada = new MedicionServicio(() => ahora);
  recuperada.restaurar(m.serializar());
  ahora = 60000;
  recuperada.sincronizar(s, 10);
  assert.equal(recuperada.informe().estado, 'interrumpido');
  assert.equal(recuperada.informe().duracion_real_s, 1);
  recuperada.sincronizar({ ...s, ejecucion_id: 'siguiente', estado: 'lista' });
  assert.equal(recuperada.informe().estado, 'sin_medicion');
  assert.equal(recuperada.informe().duracion_real_s, 0);
});

test('conserva un diagnostico que termina despues del cierre de la corrida', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'diagnostico-final' });
  m.sincronizar(s);
  ahora = 1000;
  m.sincronizar({ ...s, estado: 'finalizada' }, 10);
  const evento = m.sincronizar({ ...s, estado: 'finalizada', analisis: [{ id: 'ultimo', velocidad: 1, latencia_ms: 15 }] }, 10);
  assert.equal(m.informe().analisis.length, 1);
  assert.equal(m.informe().kpis[3].valor, 15);
  assert.equal(evento.guardar, true);
});


test('un hueco largo del navegador no acredita treinta minutos de observacion continua', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const s = estado({ ejecucion_id: 'hueco' });
  m.sincronizar(s);
  ahora = 1800000;
  m.sincronizar(s, 10);
  m.detener();
  assert.equal(m.informe().adquisicion_activa_s, 0);
  assert.equal(m.informe().estado, 'parcial');
  assert.equal(m.informe().kpis[1].valor, 1800000);
});


test('recargar conserva las exclusiones y no mezcla diagnosticos de otras corridas', () => {
  let ahora = 0;
  const m = new MedicionServicio(() => ahora);
  const vieja = { id: 'otra', corrida_id: 2, velocidad: 1, latencia_ms: 999 };
  const previa = { id: 'previa', corrida_id: 3, velocidad: 1, latencia_ms: 800 };
  const nueva = { id: 'nueva', corrida_id: 3, velocidad: 1, latencia_ms: 10 };
  const s = estado({ ejecucion_id: 'aislada', corrida_id: 3, analisis: [vieja, previa] });
  m.sincronizar(s);
  ahora = 1000;
  m.sincronizar({ ...s, analisis: [vieja, previa, nueva] }, 10);
  m.detener();
  const copia = m.serializar();
  copia.informe.analisis.push(vieja);
  const recuperada = new MedicionServicio(() => ahora);
  recuperada.restaurar(copia);
  recuperada.sincronizar({ ...s, estado: 'finalizada', analisis: [vieja, previa, nueva] }, 10);
  assert.equal(recuperada.informe().analisis.length, 1);
  assert.equal(recuperada.informe().kpis[3].valor, 10);
});
