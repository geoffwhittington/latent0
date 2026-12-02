import express from 'express';
import helmet from 'helmet';
import http from 'node:http';
import https from 'node:https';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BUILD_DIR = path.join(__dirname, 'build');
const INDEX_FILE = path.join(BUILD_DIR, 'index.html');
const API_URL = new URL(process.env.LATENT0_API_URL || 'http://127.0.0.1:8788');
const PORT = Number(process.env.PORT || 8080);

const app = express();
app.set('trust proxy', true);
app.disable('x-powered-by');

app.use(
  helmet({
    contentSecurityPolicy: false,
  })
);

app.use((req, res, next) => {
  const startedAt = process.hrtime.bigint();
  const requestPath = (req.originalUrl || req.url || '').split('?')[0] || '/';
  res.on('finish', () => {
    const durationMs = Number(process.hrtime.bigint() - startedAt) / 1e6;
    console.info(
      JSON.stringify({
        type: 'http_request',
        service: 'web',
        method: req.method,
        path: requestPath,
        status: res.statusCode,
        duration_ms: Math.round(durationMs * 100) / 100,
      })
    );
  });
  next();
});

// Proxy /api/* -> LATENT0_API_URL/* (supports SSE streaming)
app.use('/api', (req, res) => {
  const targetPath = req.url === '/' ? '' : req.url;
  const basePath = API_URL.pathname.replace(/\/$/, '');
  const fullPath = `${basePath}${targetPath}` || '/';
  const client = API_URL.protocol === 'https:' ? https : http;

  const headers = { ...req.headers };
  delete headers.host;
  delete headers.connection;

  const proxyReq = client.request(
    {
      hostname: API_URL.hostname,
      port: API_URL.port || (API_URL.protocol === 'https:' ? 443 : 80),
      path: fullPath,
      method: req.method,
      headers,
    },
    (proxyRes) => {
      const respHeaders = { ...proxyRes.headers };
      const isSse = String(respHeaders['content-type'] || '').includes('text/event-stream');
      if (isSse) {
        respHeaders['cache-control'] = 'no-cache, no-transform';
        respHeaders['x-accel-buffering'] = 'no';
      }
      res.writeHead(proxyRes.statusCode || 502, respHeaders);
      if (isSse && typeof res.flushHeaders === 'function') {
        res.flushHeaders();
      }
      proxyRes.pipe(res, { end: true });
    }
  );

  res.on('close', () => {
    if (!res.writableEnded) {
      proxyReq.destroy();
    }
  });

  proxyReq.on('error', (err) => {
    if (err.code === 'ECONNRESET' && res.destroyed) return;
    if (!res.headersSent) {
      res.status(502).json({ error: { message: `API upstream unreachable: ${err.message}` } });
    } else {
      res.end();
    }
  });

  req.pipe(proxyReq, { end: true });
});

if (fs.existsSync(BUILD_DIR)) {
  app.use(express.static(BUILD_DIR));
}

app.get('/{*splat}', (req, res) => {
  if (!fs.existsSync(INDEX_FILE)) {
    return res
      .status(503)
      .send('Web bundle not built yet. Run `npm run build` in services/web.');
  }
  return res.sendFile(INDEX_FILE);
});

app.listen(PORT, () => {
  console.log(`Latent0 web listening on http://127.0.0.1:${PORT} (API -> ${API_URL.origin})`);
});
