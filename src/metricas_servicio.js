class MedicionServicio {
  constructor(reloj = () => performance.now(), fecha = () => new Date().toISOString()) {
    this.reloj = reloj;
    this.fecha = fecha;
    this.inicio = null;
    this.fin = null;
    this.activa = false;
    this.pausada = false;
    this.pausasMs = 0;
    this.interrumpida = false;
    this.acelerada = false;
    this.velocidades = new Set();
    this.ejecucionId = null;
    this.corridaId = null;
    this.escenario = null;
    this.id = null;
    this.iniciada_en = null;
    this.finalizada_en = null;
    this.sondeos = [];
    this.analisis = new Map();
    this.muestras = new Map();
    this.muestrasVistas = new Set();
  }

  iniciar(estado) {
    if (this.activa) throw new Error('Ya existe una medición en curso.');
    if (!estado || estado.estado !== 'en_curso') {
      throw new Error('Inicia una corrida para comenzar la medición.');
    }
    this.id = globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
    this.interrumpida = false;
    this.pausada = false;
    this.pausasMs = 0;
    this.ejecucionId = estado.ejecucion_id || null;
    this.corridaId = estado.corrida_id;
    this.escenario = estado.escenario || null;
    this.inicio = this.reloj();
    this.iniciada_en = this.fecha();
    this.fin = null;
    this.finalizada_en = null;
    this.activa = true;
    this.acelerada = estado.velocidad !== 1;
    this.velocidades = new Set([estado.velocidad]);
    this.ultimoPanel = this.inicio;
    this.ultimoSondeo = this.inicio;
    this.ultimaAdquisicionActiva = estado.velocidad === 1;
    this.adquisicionMs = 0;
    this.sondeos = [];
    this.analisis = new Map();
    this.muestras = new Map();
    this.muestrasVistas = new Set();
    this.preexistentes = new Set((estado.analisis || []).map(a => a.id));
    this.preexistentesMuestras = new Set((estado.adquisiciones || []).map(a => a.id));
  }

  registrar(correcta, estado, peticionMs) {
    if (!this.activa || this.pausada) return;
    const ahora = this.reloj();
    if (estado) {
      this.velocidades.add(estado.velocidad);
      if (estado.velocidad !== 1) this.acelerada = true;
    }
    const muestra = estado && estado.ultima_muestra;
    const nueva = muestra && !this.muestrasVistas.has(muestra.id);
    if (correcta && muestra) this.muestrasVistas.add(muestra.id);
    const edad = correcta && nueva && estado && estado.estado === 'en_curso' && estado.velocidad === 1 &&
      Number.isFinite(estado.edad_muestra_ms) ? estado.edad_muestra_ms + peticionMs : null;
    const adquiriendo = correcta && estado && estado.estado === 'en_curso' && estado.velocidad === 1;
    if (adquiriendo && this.ultimaAdquisicionActiva && ahora - this.ultimoSondeo <= 5000) this.adquisicionMs += ahora - this.ultimoSondeo;
    this.ultimaAdquisicionActiva = Boolean(adquiriendo);
    this.ultimoSondeo = ahora;
    this.sondeos.push({
      tiempo_real_s: (ahora - this.inicio - this.pausasMs) / 1000,
      recibida_en: this.fecha(),
      adquirida_en: muestra ? muestra.adquirida_en || null : null,
      correcta,
      peticion_ms: peticionMs,
      intervalo_panel_ms: correcta ? ahora - this.ultimoPanel : null,
      retraso_medicion_ms: edad,
      muestra_id: muestra ? muestra.id : null,
      corrida_id: estado ? estado.corrida_id : null,
      velocidad: estado ? estado.velocidad : null,
    });
    if (correcta) {
      this.recoger(estado);
      this.ultimoPanel = ahora;
    }
  }

  recoger(estado) {
    if (this.inicio === null) return;
    for (const a of estado.adquisiciones || []) {
      if (!this.preexistentesMuestras.has(a.id)) this.muestras.set(a.id, { ...a });
    }
    for (const a of estado.analisis || []) {
      if (a.corrida_id !== undefined && this.corridaId != null && a.corrida_id !== this.corridaId) continue;
      if (!this.preexistentes.has(a.id)) this.analisis.set(a.id, { ...a });
      if (!this.preexistentes.has(a.id) && a.velocidad !== 1) this.acelerada = true;
    }
  }

  suspender() {
    if (!this.activa || this.pausada) return;
    this.pausaInicio = this.reloj();
    this.pausada = true;
    this.ultimaAdquisicionActiva = false;
  }

  continuar(estado) {
    if (!this.activa || !this.pausada) return;
    const ahora = this.reloj();
    this.pausasMs += ahora - this.pausaInicio;
    this.pausada = false;
    this.ultimoPanel = ahora;
    this.ultimoSondeo = ahora;
    this.ultimaAdquisicionActiva = estado.velocidad === 1;
  }

  detener(instante = this.reloj(), fecha = this.fecha()) {
    if (!this.activa) return;
    this.fin = this.pausada ? this.pausaInicio : instante;
    this.finalizada_en = fecha;
    this.activa = false;
    this.pausada = false;
  }

  sincronizar(estado, peticionMs = null) {
    const evento = { anterior: null, cambio: false, guardar: false };
    if (!estado.ejecucion_id) return evento;
    if (this.ejecucionId !== estado.ejecucion_id) {
      if (this.inicio !== null) {
        this.interrumpida = this.activa || this.interrumpida;
        this.detener();
        evento.anterior = this.serializar();
      }
      Object.assign(this, new MedicionServicio(this.reloj, this.fecha));
      this.ejecucionId = estado.ejecucion_id;
      evento.cambio = true;
    }
    if (estado.estado === 'en_curso') {
      if (this.inicio === null) { this.iniciar(estado); evento.guardar = true; }
      else if (this.pausada) { this.continuar(estado); evento.guardar = true; }
    }
    if (peticionMs !== null) this.registrar(true, estado, peticionMs);
    const cantidad = this.analisis.size + this.muestras.size;
    this.recoger(estado);
    if (!this.activa && cantidad !== this.analisis.size + this.muestras.size) evento.guardar = true;
    if (estado.estado === 'pausada' && this.activa && !this.pausada) {
      this.suspender();
      evento.guardar = true;
    }
    if (estado.estado === 'finalizada' && this.activa) {
      const retraso = Date.parse(this.fecha()) - Date.parse(estado.finalizada_en);
      const fin = Number.isFinite(retraso) ? Math.max(this.inicio + this.pausasMs, this.reloj() - Math.max(0, retraso)) : this.reloj();
      this.detener(fin, estado.finalizada_en || this.fecha());
      evento.guardar = true;
    }
    return evento;
  }

  informe() {
    const duracion = this.inicio === null ? 0 : ((this.fin === null ? this.pausada ? this.pausaInicio : this.reloj() : this.fin) - this.inicio - this.pausasMs) / 1000;
    const correctos = this.sondeos.filter(s => s.correcta).length;
    const intervalos = this.sondeos.filter(s => s.intervalo_panel_ms !== null).map(s => s.intervalo_panel_ms);
    const edades = this.sondeos.filter(s => s.retraso_medicion_ms !== null).map(s => s.retraso_medicion_ms);
    const analisis = [...this.analisis.values()];
    const completo = !this.interrumpida && !this.activa && duracion >= 1800 && (this.adquisicionMs || 0) >= 1800000 && !this.acelerada;
    const maximo = valores => valores.length ? Math.max(...valores) : null;
    const muestras = [...this.muestras.values()];
    const periodos = muestras.map(m => m.periodo_real_ms).filter(v => Number.isFinite(v)).sort((a, b) => a - b);
    const estadistica = p => periodos.length ? periodos[Math.max(0, Math.ceil(p * periodos.length) - 1)] : null;
    const disponibilidad = this.sondeos.length ? correctos / this.sondeos.length * 100 : null;
    const crear = (nombre, valor, unidad, n, meta, cumple, metodo) => ({
      nombre, valor, unidad, n, meta, cumple: completo && valor !== null ? cumple(valor) : null, metodo,
    });
    return {
      ejecucion_id: this.ejecucionId || null,
      corrida_id: this.corridaId || null,
      escenario: this.escenario || null,
      iniciada_en: this.iniciada_en || null,
      finalizada_en: this.finalizada_en || null,
      duracion_real_s: duracion,
      adquisicion_activa_s: (this.adquisicionMs || 0) / 1000,
      metodo_adquisicion: 'Intervalos de hasta 5 s entre sondeos correctos consecutivos que reportan adquisición activa a 1×; los huecos mayores no acreditan observación continua.',
      objetivo_ensayo_s: 1800,
      estado: this.inicio === null ? 'sin_medicion' : this.activa ? this.pausada ? 'pausado' : 'en_curso' : this.interrumpida ? 'interrumpido' : completo ? 'completo' : 'parcial',
      modo_1x: !this.acelerada,
      tipo_ensayo: this.inicio === null ? null : this.velocidades.size > 1 ? 'mixto' : this.acelerada ? 'acelerado' : 'nominal',
      velocidades_observadas: this.velocidades ? [...this.velocidades] : [],
      origen: 'simulacion_local',
      metodo_duracion: 'Tiempo real de seguimiento de la corrida; excluye sus pausas y termina al finalizarla.',
      sondeos_correctos: correctos,
      sondeos_fallidos: this.sondeos.length - correctos,
      kpis: [
        crear('Disponibilidad observada', disponibilidad, '%', this.sondeos.length, '> 99 %', v => v > 99,
          'Sondeos correctos / sondeos completados. Un fallo o timeout cuenta como sondeo fallido; no equivale a tiempo de actividad medido continuamente.'),
        crear('Actualización del panel', maximo(intervalos), 'ms', intervalos.length, '≤ 5000 ms', v => v <= 5000,
          'Mayor intervalo real entre actualizaciones correctas. El primer intervalo comienza al iniciar el ensayo; los fallos alargan el siguiente intervalo.'),
        crear('Retraso de medición', maximo(edades), 'ms', edades.length, '< 2000 ms', v => v < 2000,
          'Primera recepción de cada muestra a 1×: tiempo real desde la adquisición registrada hasta servirla + duración completa de la petición como cota superior. La fuente es el simulador local.'),
        crear('Latencia del diagnóstico', maximo(analisis.map(a => a.latencia_ms)), 'ms', analisis.length, '≤ 500 ms', v => v <= 500,
          'Máximo del tiempo de características + reducción + clasificación medido por el diagnosticador. Excluye análisis anteriores al inicio del ensayo.'),
      ],
      periodos_adquisicion: { n: periodos.length, mediana_ms: estadistica(.5), p95_ms: estadistica(.95), maximo_ms: maximo(periodos) },
      muestras: muestras.map(m => ({ ...m })),
      sondeos: this.sondeos.map(s => ({ ...s })),
      analisis: analisis.map(a => ({ ...a })),
    };
  }

  serializar() {
    return { version: 1, id: this.id, guardada_en: this.fecha(), activa: this.activa,
      interrumpida: Boolean(this.interrumpida),
      preexistentes_analisis: [...(this.preexistentes || [])],
      preexistentes_muestras: [...(this.preexistentesMuestras || [])], informe: this.informe() };
  }

  restaurar(copia) {
    const r = copia && copia.informe;
    if (!copia || copia.version !== 1 || !/^[a-zA-Z0-9_-]{1,80}$/.test(copia.id || '') ||
        !r || !Number.isFinite(r.duracion_real_s) || r.duracion_real_s < 0 ||
        !Array.isArray(r.sondeos) || !Array.isArray(r.analisis) || !Array.isArray(r.muestras) ||
        !Array.isArray(r.velocidades_observadas) || !Number.isFinite(r.adquisicion_activa_s)) return false;
    this.id = copia.id;
    this.ejecucionId = r.ejecucion_id || null;
    this.corridaId = r.corrida_id;
    this.escenario = r.escenario || null;
    this.pausada = false;
    this.pausasMs = 0;
    this.inicio = this.reloj() - r.duracion_real_s * 1000;
    this.fin = this.reloj();
    this.activa = false;
    this.iniciada_en = r.iniciada_en;
    this.finalizada_en = r.finalizada_en;
    this.interrumpida = Boolean(copia.activa || copia.interrumpida);
    this.acelerada = !r.modo_1x;
    this.velocidades = new Set(r.velocidades_observadas);
    this.adquisicionMs = r.adquisicion_activa_s * 1000;
    this.sondeos = r.sondeos.map(s => ({ ...s }));
    this.analisis = new Map(r.analisis.filter(a => a.corrida_id === undefined || this.corridaId == null || a.corrida_id === this.corridaId).map(a => [a.id, { ...a }]));
    this.muestras = new Map(r.muestras.map(a => [a.id, { ...a }]));
    this.muestrasVistas = new Set(this.sondeos.map(s => s.muestra_id).filter(Boolean));
    this.preexistentes = new Set(Array.isArray(copia.preexistentes_analisis) ? copia.preexistentes_analisis : []);
    this.preexistentesMuestras = new Set(Array.isArray(copia.preexistentes_muestras) ? copia.preexistentes_muestras : []);
    return true;
  }

  csv() {
    const r = this.informe();
    const celda = valor => '"' + String(valor === null ? '' : valor).replaceAll('"', '""') + '"';
    const filas = [['KPI', 'Meta', 'Medido', 'Unidad', 'Observaciones', 'Cumple', 'Duracion real (s)', 'Adquisicion activa (s)', 'Estado del ensayo', 'Tipo de ensayo', 'Velocidades', 'Metodo']];
    for (const k of r.kpis) filas.push([k.nombre, k.meta, k.valor, k.unidad, k.n,
      k.cumple === null ? 'Pendiente' : k.cumple ? 'Sí' : 'No', r.duracion_real_s, r.adquisicion_activa_s, r.estado, r.tipo_ensayo, r.velocidades_observadas.join(' / '), k.metodo]);
    return '\uFEFF' + filas.map(f => f.map(celda).join(',')).join('\r\n');
  }
}

if (typeof module !== 'undefined' && module.exports) module.exports = { MedicionServicio };
