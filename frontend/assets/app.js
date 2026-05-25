// Sentinel front-end controller
const API = '';

async function api(path, opts = {}) {
  const res = await fetch(API + path, {
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

function grabFrame(video, scale = 1.0, mime = 'image/jpeg', quality = 0.85) {
  // video.videoWidth/Height is the raw camera frame (CSS mirror is display-only).
  // Send natural orientation to the model. The overlay canvas shares the same
  // CSS mirror as the video, so box coords drawn here line up visually.
  const w = Math.round(video.videoWidth * scale);
  const h = Math.round(video.videoHeight * scale);
  if (!w || !h) return null;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  canvas.getContext('2d').drawImage(video, 0, 0, w, h);
  return canvas.toDataURL(mime, quality);
}

function drawOverlay(canvas, video, recognitions) {
  if (!canvas || !video.videoWidth) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = video.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const sx = rect.width / video.videoWidth;
  const sy = rect.height / video.videoHeight;

  ctx.font = '600 13px Inter, sans-serif';
  ctx.lineWidth = 2;

  for (const r of recognitions) {
    // mirror x to match the CSS-flipped video display
    const x = rect.width - (r.box.x + r.box.w) * sx;
    const y = r.box.y * sy;
    const w = r.box.w * sx;
    const h = r.box.h * sy;
    const color = r.matched ? '#10b981' : '#f59e0b';
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.strokeRect(x, y, w, h);
    ctx.shadowBlur = 0;

    const label = r.matched
      ? `${r.name} · ${(r.confidence * 100).toFixed(0)}%`
      : 'Unknown';

    const padX = 8, padY = 4;
    const tw = ctx.measureText(label).width;
    const lblY = y - 24 < 0 ? y + h + 4 : y - 24;
    ctx.fillStyle = color;
    roundRect(ctx, x, lblY, tw + padX * 2, 20, 6);
    ctx.fill();
    ctx.fillStyle = '#06070b';
    ctx.fillText(label, x + padX, lblY + 14);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function app() {
  return {
    view: 'dashboard',
    clock: '',
    nav: [
      { id: 'dashboard',  label: 'Dashboard',   icon: 'layout-dashboard', badge: null },
      { id: 'enroll',     label: 'Enroll',      icon: 'user-plus',        badge: null },
      { id: 'detect',     label: 'Live Detect', icon: 'radio',            badge: null },
      { id: 'attendance', label: 'Attendance',  icon: 'list-checks',      badge: null },
      { id: 'users',      label: 'Team',        icon: 'users',            badge: null },
    ],
    stats: { total_users: 0, present_today: 0, total_attendance: 0, last_seen: null },
    users: [],
    attendance: [],
    filter: { date: '', userId: '' },
    toasts: [],

    enroll: {
      streaming: false,
      stream: null,
      capturing: false,
      captured: 0,
      targetSamples: 6,
      name: '', employeeId: '', role: 'Employee',
      lastResult: null, error: '',
    },

    detect: {
      streaming: false,
      stream: null,
      intervalMs: 700,
      timer: null,
      busy: false,
      fps: 0,
      lastElapsed: 0,
      logAttendance: true,
      events: [],
      lastTick: 0,
    },

    async init() {
      this.tickClock();
      setInterval(() => this.tickClock(), 1000);
      await this.refresh();
      this.$watch('view', () => {
        this.$nextTick(() => lucide.createIcons());
        if (this.view === 'attendance' || this.view === 'dashboard') this.loadAttendance();
        if (this.view === 'users') this.loadUsers();
      });
      this.$nextTick(() => lucide.createIcons());
    },

    tickClock() {
      this.clock = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    },

    currentTitle() {
      return { dashboard: 'Dashboard', enroll: 'Enroll Person', detect: 'Live Detection', attendance: 'Attendance Log', users: 'Team' }[this.view];
    },
    currentSub() {
      return {
        dashboard: 'Overview of presence across your space',
        enroll: 'Capture multiple angles for robust recognition',
        detect: 'Real-time face recognition and attendance logging',
        attendance: 'Searchable history of every recognised entry',
        users: 'Everyone currently enrolled in the system',
      }[this.view];
    },

    lastSeenStr() {
      if (!this.stats.last_seen) return '—';
      const d = new Date(this.stats.last_seen + 'Z');
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    },

    formatTime(ts) {
      return new Date(ts + 'Z').toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    },
    formatDateTime(ts) {
      const d = new Date(ts + 'Z');
      return d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
    },

    toast(msg, type = 'success') {
      const id = Math.random().toString(36).slice(2);
      this.toasts.push({ id, msg, type });
      this.$nextTick(() => lucide.createIcons());
      setTimeout(() => { this.toasts = this.toasts.filter(t => t.id !== id); }, 3500);
    },

    async refresh() {
      try {
        await Promise.all([this.loadStats(), this.loadUsers(), this.loadAttendance()]);
        this.$nextTick(() => lucide.createIcons());
      } catch (e) {
        this.toast(e.message, 'error');
      }
    },

    async loadStats() {
      this.stats = await api('/api/attendance/stats');
    },
    async loadUsers() {
      this.users = await api('/api/users');
    },
    async loadAttendance() {
      const q = new URLSearchParams();
      if (this.filter.date) q.set('date', this.filter.date);
      if (this.filter.userId) q.set('user_id', this.filter.userId);
      this.attendance = await api('/api/attendance' + (q.toString() ? `?${q}` : ''));
    },

    async deleteUser(id) {
      if (!confirm('Delete this person and all their data?')) return;
      await api('/api/users/' + id, { method: 'DELETE' });
      this.toast('User deleted');
      await this.refresh();
    },
    async deleteAttendance(id) {
      await api('/api/attendance/' + id, { method: 'DELETE' });
      await this.loadAttendance();
    },

    exportCSV() {
      const rows = [['Name', 'Employee ID', 'Time', 'Confidence', 'Source']];
      for (const r of this.attendance) {
        rows.push([r.user_name, r.employee_id, r.timestamp, (r.confidence * 100).toFixed(2) + '%', r.source]);
      }
      const csv = rows.map(r => r.map(c => `"${String(c).replace(/"/g, '""')}"`).join(',')).join('\n');
      const blob = new Blob([csv], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = `attendance-${new Date().toISOString().slice(0,10)}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    },

    // ----------- ENROLL -----------
    async startEnrollCamera() {
      try {
        this.enroll.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
        this.$refs.enrollVideo.srcObject = this.enroll.stream;
        this.enroll.streaming = true;
      } catch (e) { this.toast('Camera error: ' + e.message, 'error'); }
    },
    stopEnrollCamera() {
      if (this.enroll.stream) this.enroll.stream.getTracks().forEach(t => t.stop());
      this.enroll.stream = null;
      this.enroll.streaming = false;
    },
    async captureEnrollment() {
      this.enroll.error = ''; this.enroll.lastResult = null;
      this.enroll.capturing = true; this.enroll.captured = 0;
      const frames = [];
      const v = this.$refs.enrollVideo;
      for (let i = 0; i < this.enroll.targetSamples; i++) {
        await new Promise(r => setTimeout(r, 350));
        const f = grabFrame(v, 0.75);
        if (f) { frames.push(f); this.enroll.captured = frames.length; }
      }
      try {
        const res = await api('/api/enroll', {
          method: 'POST',
          body: JSON.stringify({
            name: this.enroll.name,
            employee_id: this.enroll.employeeId,
            role: this.enroll.role,
            frames,
          }),
        });
        this.enroll.lastResult = res;
        this.toast(`Enrolled ${res.user.name}`);
        await this.loadUsers(); await this.loadStats();
      } catch (e) {
        this.enroll.error = e.message;
        this.toast(e.message, 'error');
      } finally {
        this.enroll.capturing = false;
      }
      this.$nextTick(() => lucide.createIcons());
    },

    // ----------- DETECT -----------
    async startDetect() {
      try {
        this.detect.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
        this.$refs.detectVideo.srcObject = this.detect.stream;
        this.detect.streaming = true;
        this.detect.lastTick = performance.now();
        this.detect.timer = setInterval(() => this.detectTick(), this.detect.intervalMs);
      } catch (e) { this.toast('Camera error: ' + e.message, 'error'); }
    },
    stopDetect() {
      if (this.detect.timer) clearInterval(this.detect.timer);
      if (this.detect.stream) this.detect.stream.getTracks().forEach(t => t.stop());
      this.detect.stream = null;
      this.detect.streaming = false;
      const c = this.$refs.detectCanvas;
      if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    },
    async detectTick() {
      if (this.detect.busy || !this.detect.streaming) return;
      const v = this.$refs.detectVideo;
      const frame = grabFrame(v, 0.85);
      if (!frame) return;
      this.detect.busy = true;
      try {
        const res = await api('/api/recognize', {
          method: 'POST',
          body: JSON.stringify({ frame, log_attendance: this.detect.logAttendance, source: 'webcam' }),
        });
        drawOverlay(this.$refs.detectCanvas, v, res.recognitions);
        this.detect.lastElapsed = res.elapsed_ms;
        const now = performance.now();
        const dt = (now - this.detect.lastTick) / 1000;
        if (dt > 0) this.detect.fps = 0.7 * this.detect.fps + 0.3 * (1 / dt);
        this.detect.lastTick = now;
        for (const r of res.recognitions) {
          this.detect.events.unshift({
            uid: Math.random().toString(36).slice(2),
            name: r.name,
            confidence: r.confidence,
            matched: r.matched,
            attendance_marked: r.attendance_marked,
            time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
          });
        }
        this.detect.events = this.detect.events.slice(0, 50);
        if (res.recognitions.some(r => r.attendance_marked)) {
          await this.loadStats(); await this.loadAttendance();
        }
        this.$nextTick(() => lucide.createIcons());
      } catch (e) {
        console.warn('recognize error', e);
      } finally {
        this.detect.busy = false;
      }
    },
  };
}
