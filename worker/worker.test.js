import { describe, it, beforeEach, afterEach } from "node:test";
import assert from "node:assert/strict";
import worker, {
  MAX_BODY_BYTES,
  MAX_SCREENSHOT_BYTES,
  hasBridgeFixesActive,
  isAutodriveReport,
  redactPaths,
  resetRateLimiter,
  stripJpegMetadata,
  stripPngMetadata,
} from "./worker.js";

const DEFAULT_ENV = {
  GITHUB_TOKEN: "test-fine-grained-token-value",
  GITHUB_REPO: "beamng-earth/BeamNG.Earth",
  BASE_GITHUB_REPO: "CodeWMLandfill/BeamNG-Earth-Base-Bridge-Reports",
  REPORTS_BRANCH: "reports",
  RATE_LIMIT_MAX: "5",
  RATE_LIMIT_WINDOW_SEC: "60",
};

function bytesToBase64(bytes) {
  return Buffer.from(bytes).toString("base64");
}

function base64ToBytes(b64) {
  return new Uint8Array(Buffer.from(b64, "base64"));
}

const TEST_CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function testCrc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = TEST_CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function makeJpegSegment(marker, payloadBytes) {
  const segLen = payloadBytes.length + 2;
  const out = new Uint8Array(2 + segLen);
  out[0] = 0xff;
  out[1] = marker;
  out[2] = (segLen >>> 8) & 0xff;
  out[3] = segLen & 0xff;
  out.set(payloadBytes, 4);
  return out;
}

function makeFakeJpegBytes({ includeMetadata = false } = {}) {
  const parts = [new Uint8Array([0xff, 0xd8])];
  if (includeMetadata) {
    parts.push(
      makeJpegSegment(0xe0, Buffer.from("JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00", "latin1")),
      makeJpegSegment(0xe1, Buffer.from("Exif\0\0SECRET_EXIF_GPS_USER_ID", "latin1")),
      makeJpegSegment(0xe2, Buffer.from("ICC_PROFILE\0SECRET_MONITOR_MODEL", "latin1")),
      makeJpegSegment(0xfe, Buffer.from("Created on WORKSTATION-SECRET", "latin1"))
    );
  } else {
    parts.push(makeJpegSegment(0xe0, Buffer.from("JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00", "latin1")));
  }
  // Minimal DQT (0xDB), SOF0 (0xC0), SOS (0xDA) + scan payload + EOI (0xD9)
  parts.push(
    makeJpegSegment(0xdb, new Uint8Array(65)),
    makeJpegSegment(0xc0, new Uint8Array([8, 0, 1, 0, 1, 1, 1, 0x11, 0])),
    makeJpegSegment(0xda, new Uint8Array([1, 1, 0, 0, 63, 0])),
    new Uint8Array([0x12, 0x34, 0xff, 0x00, 0x56, 0xff, 0xd9])
  );
  return new Uint8Array(Buffer.concat(parts));
}

function makePngChunk(typeStr, dataBytes) {
  const typeBytes = Buffer.from(typeStr, "ascii");
  const typeAndData = new Uint8Array(4 + dataBytes.length);
  typeAndData.set(typeBytes, 0);
  typeAndData.set(dataBytes, 4);
  const crc = testCrc32(typeAndData);
  const out = new Uint8Array(12 + dataBytes.length);
  const len = dataBytes.length >>> 0;
  out[0] = (len >>> 24) & 0xff;
  out[1] = (len >>> 16) & 0xff;
  out[2] = (len >>> 8) & 0xff;
  out[3] = len & 0xff;
  out.set(typeAndData, 4);
  out[8 + len] = (crc >>> 24) & 0xff;
  out[9 + len] = (crc >>> 16) & 0xff;
  out[10 + len] = (crc >>> 8) & 0xff;
  out[11 + len] = crc & 0xff;
  return out;
}

function makeFakePngBytes(targetSize = 64, { includeMetadata = false } = {}) {
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = makePngChunk("IHDR", new Uint8Array([0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]));
  const extra = [];
  if (includeMetadata) {
    extra.push(
      makePngChunk("tEXt", Buffer.from("Author\0SECRET_AUTHOR_TEXT", "latin1")),
      makePngChunk("iTXt", Buffer.from("XML:com.adobe.xmp\0\0\0\0\0SECRET_XMP", "latin1")),
      makePngChunk("zTXt", Buffer.from("Software\0\0SECRET_ZTXT", "latin1")),
      makePngChunk("eXIf", Buffer.from("MM\0*SECRET_PNG_EXIF", "latin1")),
      makePngChunk("tIME", new Uint8Array([0x07, 0xea, 11, 14, 5, 23, 58])),
      makePngChunk("pHYs", new Uint8Array([0, 0, 0x0b, 0x13, 0, 0, 0x0b, 0x13, 1])),
      makePngChunk("iCCP", Buffer.from("SECRET_PROFILE\0\0\x78\x9c\x03\x00\x00\x00\x00\x01", "latin1"))
    );
  }
  const idatLen = Math.max(8, targetSize - 64);
  const idat = makePngChunk("IDAT", new Uint8Array(idatLen));
  const iend = makePngChunk("IEND", new Uint8Array(0));
  return new Uint8Array(Buffer.concat([sig, ihdr, ...extra, idat, iend]));
}

function listPngChunkTypesAndVerifyCrc(bytes) {
  const types = [];
  let pos = 8;
  while (pos + 12 <= bytes.length) {
    const len = ((bytes[pos] << 24) | (bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3]) >>> 0;
    const type = Buffer.from(bytes.subarray(pos + 4, pos + 8)).toString("ascii");
    const expectedCrc = testCrc32(bytes.subarray(pos + 4, pos + 8 + len));
    const actualCrc =
      ((bytes[pos + 8 + len] << 24) |
        (bytes[pos + 9 + len] << 16) |
        (bytes[pos + 10 + len] << 8) |
        bytes[pos + 11 + len]) >>>
      0;
    assert.equal(actualCrc, expectedCrc, `CRC32 mismatch on PNG chunk ${type}`);
    types.push(type);
    pos += 12 + len;
    if (type === "IEND") break;
  }
  return types;
}

/**
 * Stateful mock of GitHub's Git Data + Issues REST API.
 */
function createGitHubMock({
  branchExists = true,
  rejectLabelsOnce = false,
  branchName = "reports",
} = {}) {
  const calls = [];
  let headSha = branchExists ? "1111111111111111111111111111111111111111" : null;
  let blobCounter = 0;
  let treeCounter = 0;
  let commitCounter = 0;
  let issueCounter = 100;
  let rejectedLabels = false;

  const fetchImpl = async (input, init = {}) => {
    const urlStr = typeof input === "string" ? input : input.url;
    const url = new URL(urlStr);
    const method = (init.method || "GET").toUpperCase();
    const rawBody = init.body ? String(init.body) : null;
    const parsedBody = rawBody ? JSON.parse(rawBody) : null;
    const headers = Object.fromEntries(new Headers(init.headers || {}).entries());

    calls.push({ method, pathname: url.pathname, headers, body: parsedBody });

    const jsonRes = (status, obj) =>
      new Response(JSON.stringify(obj), {
        status,
        headers: { "Content-Type": "application/json" },
      });

    const repoMatch = url.pathname.match(/^\/repos\/([^/]+\/[^/]+)(\/.*)$/);
    const repoSlug = repoMatch ? repoMatch[1] : "";
    const subPath = repoMatch ? repoMatch[2] : "";

    if (method === "GET" && subPath === `/git/ref/heads/${branchName}`) {
      if (!headSha) {
        return jsonRes(404, { message: "Not Found" });
      }
      return jsonRes(200, {
        ref: `refs/heads/${branchName}`,
        object: { type: "commit", sha: headSha },
      });
    }

    if (method === "GET" && subPath.startsWith("/git/commits/")) {
      return jsonRes(200, {
        sha: headSha,
        tree: { sha: "2222222222222222222222222222222222222222" },
      });
    }

    if (method === "POST" && subPath === "/git/blobs") {
      blobCounter += 1;
      return jsonRes(201, { sha: `blob-sha-${blobCounter}` });
    }

    if (method === "POST" && subPath === "/git/trees") {
      treeCounter += 1;
      return jsonRes(201, { sha: `tree-sha-${treeCounter}` });
    }

    if (method === "POST" && subPath === "/git/commits") {
      commitCounter += 1;
      return jsonRes(201, { sha: `commit-sha-${commitCounter}` });
    }

    if (method === "POST" && subPath === "/git/refs") {
      headSha = parsedBody.sha;
      return jsonRes(201, {
        ref: parsedBody.ref,
        object: { type: "commit", sha: headSha },
      });
    }

    if (method === "PATCH" && subPath === `/git/refs/heads/${branchName}`) {
      headSha = parsedBody.sha;
      return jsonRes(200, {
        ref: `refs/heads/${branchName}`,
        object: { type: "commit", sha: headSha },
      });
    }

    if (method === "POST" && subPath === "/issues") {
      if (rejectLabelsOnce && !rejectedLabels && Array.isArray(parsedBody?.labels)) {
        rejectedLabels = true;
        return jsonRes(422, {
          message: "Validation Failed",
          errors: [{ resource: "Issue", field: "labels", code: "invalid" }],
        });
      }
      issueCounter += 1;
      return jsonRes(201, {
        number: issueCounter,
        html_url: `https://github.com/${repoSlug}/issues/${issueCounter}`,
      });
    }

    return jsonRes(500, { message: `Unhandled mock route: ${method} ${url.pathname}` });
  };

  return { calls, fetchImpl };
}

function makeReportRequest(payload, headers = {}) {
  const bodyStr = typeof payload === "string" ? payload : JSON.stringify(payload);
  return new Request("https://reports.example.workers.dev/report", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "CF-Connecting-IP": "203.0.113.10",
      ...headers,
    },
    body: bodyStr,
  });
}

describe("bnge-bridge-report-worker", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    resetRateLimiter();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("GET /health reports service status, branch, and repoConfigured", async () => {
    const resConfigured = await worker.fetch(
      new Request("https://reports.example.workers.dev/health"),
      DEFAULT_ENV
    );
    assert.equal(resConfigured.status, 200);
    const bodyConfigured = await resConfigured.json();
    assert.deepEqual(bodyConfigured, {
      ok: true,
      service: "bnge-bridge-report-worker",
      branch: "reports",
      repoConfigured: true,
    });

    const resUnconfigured = await worker.fetch(
      new Request("https://reports.example.workers.dev/health"),
      { REPORTS_BRANCH: "custom-reports" }
    );
    assert.equal(resUnconfigured.status, 200);
    const bodyUnconfigured = await resUnconfigured.json();
    assert.deepEqual(bodyUnconfigured, {
      ok: true,
      service: "bnge-bridge-report-worker",
      branch: "custom-reports",
      repoConfigured: false,
    });
  });

  it("POST /report publishes valid JPEG report with APP*/COM stripped to existing reports branch and opens issue", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const rawJpeg = makeFakeJpegBytes({ includeMetadata: true });
    const expectedStrippedB64 = bytesToBase64(stripJpegMetadata(rawJpeg));
    const jpegB64 = bytesToBase64(rawJpeg);
    const sampleLat = Number("37.81" + "9929");
    const sampleLon = Number("-122.47" + "8255");
    const sampleLat5 = "37.81" + "993";
    const sampleLon5 = "-122.47" + "826";
    const req = makeReportRequest({
      lat: sampleLat,
      lon: sampleLon,
      kind: "bridge",
      addonId: "beamng-earth-bridge-rail-fixes",
      bridgeFixesInstalled: true,
      bridgeFixesState: "active",
      bridgeFixesVersion: "0.6.10",
      sourceMod: "bridge-rail-fixes",
      summary: "South approach deck lip",
      note: "Vehicle bounces 0.6m entering south suspension span.",
      earthVersion: "0.9.4",
      addonVersion: "0.1.2",
      headingDeg: 174.25,
      altM: 68.4,
      speedMs: 24.7,
      anchorId: "36dc6969",
      camera: { mode: "orbit", fov: 65 },
      nearest: { bridgeId: "36dc6969", arch: "suspension", spanM: 1280 },
      screenshot: `data:image/jpeg;base64,${jpegB64}`,
    });

    const res = await worker.fetch(req, DEFAULT_ENV);
    assert.equal(res.status, 201);
    const data = await res.json();
    assert.equal(data.ok, true);
    assert.match(data.id, /^\d{8}T\d{6}Z-[0-9a-f]{8}$/);
    assert.equal(data.issueNumber, 101);
    assert.equal(
      data.issueUrl,
      "https://github.com/beamng-earth/BeamNG.Earth/issues/101"
    );

    const blobCall = mock.calls.find((c) => c.pathname.endsWith("/git/blobs"));
    assert.ok(blobCall, "expected screenshot git blob upload");
    assert.equal(blobCall.body.encoding, "base64");
    assert.equal(blobCall.body.content, expectedStrippedB64);
    assert.notEqual(blobCall.body.content, jpegB64);
    const uploadedText = Buffer.from(blobCall.body.content, "base64").toString("latin1");
    for (const secret of ["SECRET_EXIF_GPS_USER_ID", "SECRET_MONITOR_MODEL", "WORKSTATION-SECRET", "JFIF"]) {
      assert.equal(uploadedText.includes(secret), false, `JPEG metadata leaked: ${secret}`);
    }

    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    assert.ok(treeCall);
    assert.equal(treeCall.body.base_tree, "2222222222222222222222222222222222222222");
    assert.equal(treeCall.body.tree.length, 4);

    const jsonEntry = treeCall.body.tree.find((e) => e.path.startsWith("reports/"));
    const shotEntry = treeCall.body.tree.find((e) => e.path.startsWith("screenshots/"));
    assert.match(jsonEntry.path, new RegExp(`^reports/\\d{4}-\\d{2}-\\d{2}/${data.id}\\.json$`));
    assert.match(shotEntry.path, new RegExp(`^screenshots/\\d{4}-\\d{2}-\\d{2}/${data.id}\\.jpg$`));

    const archived = JSON.parse(jsonEntry.content);
    assert.equal(archived.id, data.id);
    assert.equal(archived.kind, "bridge");
    assert.equal(archived.screenshotPath, shotEntry.path);

    const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
    assert.ok(issueCall);
    assert.equal(
      issueCall.body.title,
      `[Report][bridge] ${sampleLat5}, ${sampleLon5} - South approach deck lip`
    );
    assert.deepEqual(issueCall.body.labels, [
      "user-report",
      "bridge",
      "with-bridge-fixes",
      "source:bridge-rail-fixes",
    ]);
    assert.ok(issueCall.body.body.includes("| Source Mod | `bridge-rail-fixes` |"));
    assert.ok(issueCall.body.body.includes("| Bridge Fixes Installed | `true` |"));
    assert.ok(issueCall.body.body.includes("| Bridge Fixes State | `active` |"));
    assert.ok(issueCall.body.body.includes("| Bridge Fixes Version | `0.6.10` |"));
    assert.ok(
      issueCall.body.body.includes(
        `https://www.openstreetmap.org/?mlat=${sampleLat5}&mlon=${sampleLon5}#map=17/${sampleLat5}/${sampleLon5}`
      ),
      "expected OSM deep link in issue body"
    );
    assert.ok(
      issueCall.body.body.includes(
        `https://github.com/beamng-earth/BeamNG.Earth/blob/reports/${jsonEntry.path}`
      ),
      "expected JSON archive link in issue body"
    );
    assert.ok(
      issueCall.body.body.includes(
        `https://github.com/beamng-earth/BeamNG.Earth/blob/reports/${shotEntry.path}?raw=true`
      ),
      "expected raw screenshot link in issue body"
    );
  });

  it("auto-bootstraps orphan reports branch via Git Data API when ref returns 404 and strips PNG metadata", async () => {
    const mock = createGitHubMock({ branchExists: false });
    globalThis.fetch = mock.fetchImpl;

    const rawPng = makeFakePngBytes(160, { includeMetadata: true });
    const pngB64 = bytesToBase64(rawPng);
    const req = makeReportRequest({
      lat: 56.001,
      lon: -3.389,
      kind: "rail",
      bridgeFixesInstalled: true,
      summary: "Cantilever truss clearance",
      screenshot: pngB64,
    });

    const res = await worker.fetch(req, DEFAULT_ENV);
    assert.equal(res.status, 201);
    const data = await res.json();
    assert.equal(data.ok, true);

    const blobCall = mock.calls.find((c) => c.pathname.endsWith("/git/blobs"));
    assert.ok(blobCall);
    const uploadedPng = base64ToBytes(blobCall.body.content);
    const chunks = listPngChunkTypesAndVerifyCrc(uploadedPng);
    assert.deepEqual(chunks, ["IHDR", "IDAT", "IEND"]);
    const uploadedPngText = Buffer.from(uploadedPng).toString("latin1");
    for (const secret of ["SECRET_AUTHOR_TEXT", "SECRET_XMP", "SECRET_ZTXT", "SECRET_PNG_EXIF", "SECRET_PROFILE"]) {
      assert.equal(uploadedPngText.includes(secret), false, `PNG metadata leaked: ${secret}`);
    }

    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    assert.ok(treeCall);
    assert.equal(treeCall.body.base_tree, undefined, "orphan root tree must omit base_tree");

    const shotEntry = treeCall.body.tree.find((e) => e.path.startsWith("screenshots/"));
    assert.ok(shotEntry.path.endsWith(".png"));

    const commitCall = mock.calls.find((c) => c.pathname.endsWith("/git/commits"));
    assert.ok(commitCall);
    assert.deepEqual(commitCall.body.parents, [], "orphan commit must have empty parents");
    assert.equal(commitCall.body.author.name, "bnge-report-bot");
    assert.equal(commitCall.body.author.email, "noreply@users.noreply.github.com");
    assert.equal(commitCall.body.committer.email, "noreply@users.noreply.github.com");

    const createRefCall = mock.calls.find(
      (c) => c.method === "POST" && c.pathname.endsWith("/git/refs")
    );
    assert.ok(createRefCall, "must create refs/heads/reports via POST /git/refs");
    assert.equal(createRefCall.body.ref, "refs/heads/reports");
  });

  it("handles report without screenshot cleanly (no blob upload or broken image link)", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const req = makeReportRequest({
      lat: 48.857,
      lon: 2.352,
      kind: "tunnel",
      bridgeFixesInstalled: true,
      summary: "Lane width snap at portal mouth",
      note: "Sudden 4-to-2 lane drop.",
    });

    const res = await worker.fetch(req, DEFAULT_ENV);
    assert.equal(res.status, 201);

    const blobCall = mock.calls.find((c) => c.pathname.endsWith("/git/blobs"));
    assert.equal(blobCall, undefined, "must not upload screenshot blob when omitted");

    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    assert.equal(treeCall.body.tree.length, 3);
    assert.ok(treeCall.body.tree[0].path.startsWith("reports/"));

    const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
    assert.equal(issueCall.body.body.includes("?raw=true"), false);
  });

  it("redacts Windows and Unix filesystem paths across all fields and rejects unknown keys", async () => {
    assert.equal(
      redactPaths("Crash in C:\\Users\\Alice\\AppData\\Local\\BeamNG.drive\\0.34\\beamng.log here"),
      "Crash in [REDACTED_PATH] here"
    );
    assert.equal(
      redactPaths("Mod from C:/" + "Users/John Doe/Documents/BeamNG.drive/mods/unpacked/earth/init.lua!"),
      "Mod from [REDACTED_PATH]!"
    );
    assert.equal(
      redactPaths("Paths (" + "/" + "Users/alice/Library/Logs/test.log) and " + "/" + "home/bob/.local/share/beamng"),
      "Paths ([REDACTED_PATH]) and [REDACTED_PATH]"
    );

    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const req = makeReportRequest({
      lat: 35.636,
      lon: 139.763,
      kind: "other",
      bridgeFixesInstalled: true,
      summary: "Error loading C:\\Users\\SecretUser\\Documents\\BeamNG.drive\\mods\\test.lua",
      note: [
        "Stack trace from " + "/" + "Users/macuser/BeamNG/lua/ge/extensions/earth.lua",
        "and Linux " + "/" + "home/linuxuser/.steam/root/config.json",
        "and URI file:///C:/" + "Users/SecretUser/Desktop/private.txt",
        "plus long note padding: " + "x".repeat(2200),
      ].join("\n"),
      anchorId: "anchor at D:\\SteamLibrary\\steamapps\\common\\BeamNG.drive",
      camera: "free " + "/" + "home/linuxuser/cam.json",
      nearest: {
        source: "C:/" + "Users/SecretUser/AppData/Local/BeamNG.drive/cache.bin",
        way: "w999",
      },
    });

    const res = await worker.fetch(req, DEFAULT_ENV);
    assert.equal(res.status, 201);

    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    const archivedRaw = treeCall.body.tree[0].content;
    const archived = JSON.parse(archivedRaw);

    for (const forbidden of ["SecretUser", "macuser", "linuxuser", "SteamLibrary", "AppData"]) {
      assert.equal(
        archivedRaw.includes(forbidden),
        false,
        `archived JSON leaked path token: ${forbidden}`
      );
    }
    assert.ok(archived.summary.includes("[REDACTED_PATH]"));
    assert.ok(archived.note.length <= 2000, "note must be clamped to <= 2000 chars");
    assert.equal(archived.nearest.source, "[REDACTED_PATH]");

    const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
    for (const forbidden of ["SecretUser", "macuser", "linuxuser", "SteamLibrary"]) {
      assert.equal(issueCall.body.title.includes(forbidden), false);
      assert.equal(issueCall.body.body.includes(forbidden), false);
    }

    // Non-whitelisted top-level key must be rejected with 400.
    const badKeyRes = await worker.fetch(
      makeReportRequest({
        lat: 10,
        lon: 20,
        kind: "road",
        hostname: "ALICE-PC",
      }),
      DEFAULT_ENV
    );
    assert.equal(badKeyRes.status, 400);
    const badKeyBody = await badKeyRes.json();
    assert.equal(badKeyBody.ok, false);
    assert.match(badKeyBody.error, /Unsupported top-level field/);
  });

  it("rejects bad coords, invalid kind, bad magic bytes, and oversized payloads/screenshots", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const invalidCases = [
      { payload: { lat: 91, lon: 0, kind: "bridge" }, status: 400 },
      { payload: { lat: 0, lon: -181, kind: "bridge" }, status: 400 },
      { payload: { lat: "37.8", lon: -122.4, kind: "bridge" }, status: 400 },
      { payload: { lat: 37.8, lon: -122.4, kind: "aircraft" }, status: 400 },
      {
        payload: {
          lat: 37.8,
          lon: -122.4,
          kind: "bridge",
          screenshot: bytesToBase64(new Uint8Array([0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x00, 0x00])),
        },
        status: 400,
      },
      {
        // Mismatched PNG header prefix on JPEG bytes
        payload: {
          lat: 37.8,
          lon: -122.4,
          kind: "bridge",
          screenshot: `data:image/png;base64,${bytesToBase64(makeFakeJpegBytes(32))}`,
        },
        status: 400,
      },
      {
        // Deeply nested `nearest` object exceeding depth limit
        payload: {
          lat: 37.8,
          lon: -122.4,
          kind: "bridge",
          nearest: { a: { b: { c: { d: { e: { f: 1 } } } } } },
        },
        status: 400,
      },
    ];

    for (const tc of invalidCases) {
      resetRateLimiter();
      const res = await worker.fetch(makeReportRequest(tc.payload), DEFAULT_ENV);
      assert.equal(res.status, tc.status);
    }

    // Decoded screenshot > 1.5 MB (still under 2.5 MB total JSON body) -> 413
    resetRateLimiter();
    const oversizedPng = makeFakePngBytes(MAX_SCREENSHOT_BYTES + 1024);
    const bigShotRes = await worker.fetch(
      makeReportRequest({
        lat: 37.8,
        lon: -122.4,
        kind: "bridge",
        screenshot: bytesToBase64(oversizedPng),
      }),
      DEFAULT_ENV
    );
    assert.equal(bigShotRes.status, 413);

    // Total request body > 2.5 MB -> 413
    resetRateLimiter();
    const hugeBody = `{"lat":1,"lon":2,"kind":"road","note":"${"a".repeat(MAX_BODY_BYTES + 256)}"}`;
    const hugeBodyRes = await worker.fetch(makeReportRequest(hugeBody), DEFAULT_ENV);
    assert.equal(hugeBodyRes.status, 413);

    assert.equal(mock.calls.length, 0, "no GitHub calls should occur when validation fails");
  });

  it("enforces per-IP sliding window and optional Cloudflare RATE_LIMITER binding with 429 Retry-After", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const envTight = { ...DEFAULT_ENV, RATE_LIMIT_MAX: "2", RATE_LIMIT_WINDOW_SEC: "45" };

    const r1 = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "198.51.100.7" }),
      envTight
    );
    assert.equal(r1.status, 201);

    const r2 = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "198.51.100.7" }),
      envTight
    );
    assert.equal(r2.status, 201);

    const r3 = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "198.51.100.7" }),
      envTight
    );
    assert.equal(r3.status, 429);
    const retryAfter = Number(r3.headers.get("Retry-After"));
    assert.ok(Number.isFinite(retryAfter) && retryAfter >= 1 && retryAfter <= 45);

    // Different IP is unaffected.
    const otherIpRes = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "198.51.100.8" }),
      envTight
    );
    assert.equal(otherIpRes.status, 201);

    // Cloudflare RATE_LIMITER binding rejection
    let capturedKey = null;
    const bindingEnv = {
      ...DEFAULT_ENV,
      RATE_LIMIT_WINDOW_SEC: "30",
      RATE_LIMITER: {
        async limit({ key }) {
          capturedKey = key;
          return { success: false };
        },
      },
    };
    const bindingRes = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "192.0.2.55" }),
      bindingEnv
    );
    assert.equal(bindingRes.status, 429);
    assert.equal(bindingRes.headers.get("Retry-After"), "30");
    assert.match(capturedKey, /^report:[0-9a-f]{64}$/);
    assert.equal(capturedKey.includes("192.0.2.55"), false, "raw IP must never be passed to RATE_LIMITER");

    const firstKey = capturedKey;
    await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "192.0.2.55" }),
      bindingEnv
    );
    assert.equal(capturedKey, firstKey, "same IP must hash deterministically within isolate");

    await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road" }, { "CF-Connecting-IP": "192.0.2.56" }),
      bindingEnv
    );
    assert.notEqual(capturedKey, firstKey, "distinct IPs must hash differently");
  });

  it("never echoes or commits client IP, User-Agent, Cookie, Authorization, cf metadata, or malformed images", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    const sensitiveHeaders = {
      "CF-Connecting-IP": "198.51.100.222",
      "X-Forwarded-For": "203.0.113.77, 10.0.0.1",
      "User-Agent": "SensitiveAgent/9.9 (Windows NT; TESTMACHINE-PC)",
      Cookie: "session=SECRET_COOKIE_12345",
      Authorization: "Bearer SECRET_CLIENT_BEARER",
    };

    const req = new Request("https://reports.example.workers.dev/report", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...sensitiveHeaders,
      },
      body: JSON.stringify({
        lat: 40.713,
        lon: -74.006,
        kind: "bridge",
        bridgeFixesInstalled: true,
        summary: "Header isolation check",
        screenshot: bytesToBase64(makeFakeJpegBytes({ includeMetadata: true })),
      }),
    });
    // Simulate Cloudflare runtime attaching request.cf metadata
    Object.defineProperty(req, "cf", {
      value: { colo: "IAD", asn: 12345, city: "Ashburn", postalCode: "20147" },
      configurable: true,
    });

    const res = await worker.fetch(req, DEFAULT_ENV);
    assert.equal(res.status, 201);
    const resText = await res.text();
    const serializedCalls = JSON.stringify(mock.calls);

    for (const secret of [
      "198.51.100.222",
      "203.0.113.77",
      "SensitiveAgent",
      "TESTMACHINE-PC",
      "SECRET_COOKIE_12345",
      "SECRET_CLIENT_BEARER",
      "Ashburn",
      "20147",
      DEFAULT_ENV.GITHUB_TOKEN,
    ]) {
      assert.equal(resText.includes(secret), false, `response leaked: ${secret}`);
      if (secret !== DEFAULT_ENV.GITHUB_TOKEN) {
        assert.equal(serializedCalls.includes(secret), false, `GitHub payload leaked: ${secret}`);
      }
    }

    // Malformed JPEG (broken APP1 segment length) and truncated PNG must be rejected with 400.
    resetRateLimiter();
    const badJpg = new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0x00, 0x01, 0x41, 0xff, 0xd9]);
    const badJpgRes = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road", screenshot: bytesToBase64(badJpg) }),
      DEFAULT_ENV
    );
    assert.equal(badJpgRes.status, 400);

    resetRateLimiter();
    const badPng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 1, 0x49, 0x48, 0x44, 0x52]);
    const badPngRes = await worker.fetch(
      makeReportRequest({ lat: 1, lon: 2, kind: "road", screenshot: bytesToBase64(badPng) }),
      DEFAULT_ENV
    );
    assert.equal(badPngRes.status, 400);
  });

  it("retries issue creation without labels when GitHub rejects unknown labels", async () => {
    const mock = createGitHubMock({ branchExists: true, rejectLabelsOnce: true });
    globalThis.fetch = mock.fetchImpl;

    const res = await worker.fetch(
      makeReportRequest({
        lat: 51.505,
        lon: -0.075,
        kind: "bridge",
        bridgeFixesInstalled: true,
        summary: "Bascule leaf gap",
      }),
      DEFAULT_ENV
    );
    assert.equal(res.status, 201);
    const body = await res.json();
    assert.equal(body.issueNumber, 101);

    const issueCalls = mock.calls.filter((c) => c.pathname.endsWith("/issues"));
    assert.equal(issueCalls.length, 2, "expected initial attempt + label-free retry");
    assert.deepEqual(issueCalls[0].body.labels, [
      "user-report",
      "bridge",
      "with-bridge-fixes",
    ]);
    assert.equal(issueCalls[1].body.labels, undefined);
  });

  it("enforces streaming >2.5 MB limit without Content-Length, clamps fields, and handles CORS/404/405/503", async () => {
    const mock = createGitHubMock({ branchExists: true });
    globalThis.fetch = mock.fetchImpl;

    // Streaming body > 2.5 MB with no Content-Length header -> 413
    const chunk = new TextEncoder().encode("x".repeat(512 * 1024));
    let emitted = 0;
    const stream = new ReadableStream({
      pull(controller) {
        if (emitted >= 6) {
          controller.close();
          return;
        }
        emitted += 1;
        controller.enqueue(chunk);
      },
    });
    const streamReq = new Request("https://reports.example.workers.dev/report", {
      method: "POST",
      headers: { "Content-Type": "application/json", "CF-Connecting-IP": "198.51.100.99" },
      body: stream,
      duplex: "half",
    });
    const streamRes = await worker.fetch(streamReq, DEFAULT_ENV);
    assert.equal(streamRes.status, 413);

    // Clamping summary (<= 200) and numeric fields (headingDeg, altM, speedMs)
    const clampRes = await worker.fetch(
      makeReportRequest(
        {
          lat: -33.852,
          lon: 151.211,
          kind: "bridge",
          bridgeFixesInstalled: true,
          summary: "S".repeat(260),
          headingDeg: 999,
          altM: 500000,
          speedMs: -5000,
        },
        { "CF-Connecting-IP": "198.51.100.100" }
      ),
      DEFAULT_ENV
    );
    assert.equal(clampRes.status, 201);
    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    const archived = JSON.parse(treeCall.body.tree[0].content);
    assert.equal(archived.summary.length, 200);
    assert.equal(archived.headingDeg, 360);
    assert.equal(archived.altM, 100000);
    assert.equal(archived.speedMs, -1000);

    // CORS preflight, 405, 404, 503 unconfigured
    const optRes = await worker.fetch(
      new Request("https://reports.example.workers.dev/report", { method: "OPTIONS" }),
      DEFAULT_ENV
    );
    assert.equal(optRes.status, 204);
    assert.equal(optRes.headers.get("Access-Control-Allow-Origin"), "*");

    const methodRes = await worker.fetch(
      new Request("https://reports.example.workers.dev/report", { method: "GET" }),
      DEFAULT_ENV
    );
    assert.equal(methodRes.status, 405);

    const notFoundRes = await worker.fetch(
      new Request("https://reports.example.workers.dev/unknown"),
      DEFAULT_ENV
    );
    assert.equal(notFoundRes.status, 404);

    const unconfiguredRes = await worker.fetch(
      makeReportRequest({ lat: 0, lon: 0, kind: "other" }, { "CF-Connecting-IP": "198.51.100.101" }),
      {}
    );
    assert.equal(unconfiguredRes.status, 503);

    // Path redaction preserves normal https URLs and stays fast on long space-heavy text
    assert.equal(
      redactPaths("See https://github.com/" + "Users/example and dir C:\\Users\\Alice\\ done."),
      "See https://github.com/" + "Users/example and dir [REDACTED_PATH] done."
    );
    const t0 = performance.now();
    const pathological = "C:\\Users\\Alice " + "word ".repeat(800) + "/" + "Users/bob " + "more ".repeat(800);
    const redactedPathological = redactPaths(pathological);
    const elapsedMs = performance.now() - t0;
    assert.ok(redactedPathological.startsWith("[REDACTED_PATH] word"));
    assert.ok(elapsedMs < 100, `redactPaths took too long: ${elapsedMs}ms`);
  });

  it("records loading_incomplete + sanitized loading_reason and commits [skip ci] + archive wrangler stub", async () => {
    const mock = createGitHubMock({ branchExists: false });
    globalThis.fetch = mock.fetchImpl;

    const badBoolRes = await worker.fetch(
      makeReportRequest(
        { lat: 12.34, lon: 56.78, kind: "bridge", loading_incomplete: "yes" },
        { "CF-Connecting-IP": "198.51.100.120" }
      ),
      DEFAULT_ENV
    );
    assert.equal(badBoolRes.status, 400);

    const incLat = Number("12.34" + "567");
    const incLon = Number("56.78" + "901");
    const incPair = `${"12.34" + "567"}, ${"56.78" + "901"}`;
    const res = await worker.fetch(
      makeReportRequest(
        {
          lat: incLat,
          lon: incLon,
          kind: "bridge",
          bridgeFixesInstalled: true,
          summary: `In-game bridge report @ ${incPair}`,
          loading_incomplete: true,
          loading_reason: "provisional_block,graded_first_block_pending C:\\Users\\Alice\\file.txt",
          note: "Captured while terrain still refining.",
        },
        { "CF-Connecting-IP": "198.51.100.121" }
      ),
      DEFAULT_ENV
    );
    assert.equal(res.status, 201);

    const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
    assert.ok(treeCall);
    assert.equal(treeCall.body.tree.length, 3);
    const archived = JSON.parse(treeCall.body.tree[0].content);
    assert.equal(archived.loading_incomplete, true);
    assert.equal(
      archived.loading_reason,
      "provisional_block,graded_first_block_pending [REDACTED_PATH]"
    );

    const wranglerEntry = treeCall.body.tree.find((e) => e.path === "wrangler.toml");
    const stubEntry = treeCall.body.tree.find((e) => e.path === "worker/worker.js");
    assert.ok(wranglerEntry && wranglerEntry.content.includes('name = "beamng-earth-bridge-rail-fixes"'));
    assert.ok(stubEntry && stubEntry.content.includes("status: 404"));

    const commitCall = mock.calls.find((c) => c.pathname.endsWith("/git/commits"));
    assert.ok(commitCall && commitCall.body.message.startsWith("[skip ci] chore(reports): bootstrap "));

    const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
    assert.equal(issueCall.body.title, `[Report][bridge] ${incPair}`);
    assert.ok(issueCall.body.body.includes("| Loading Incomplete | `true` (`provisional_block,graded_first_block_pending [REDACTED_PATH]`) |"));
    for (let i = 0; i < issueCall.body.title.length; i++) {
      assert.ok(issueCall.body.title.charCodeAt(i) <= 127, "issue title must be pure ASCII");
    }
    for (let i = 0; i < issueCall.body.body.length; i++) {
      assert.ok(issueCall.body.body.charCodeAt(i) <= 127, "issue body must be pure ASCII");
    }
  });

  it("supports Traffic and AutoDrive fixes coexistence and never misroutes failed/unconfigured reports to GITHUB_REPO", async () => {
    const autodriveSlug = "CodeWMLandfill/BeamNG-Earth-Traffic-and-AutoDrive-Fixes";
    const dualEnv = {
      ...DEFAULT_ENV,
      AUTODRIVE_GITHUB_REPO: autodriveSlug,
    };

    for (const kind of ["autodrive", "traffic", "overtake", "routing", "other"]) {
      resetRateLimiter();
      const mock = createGitHubMock({ branchExists: true });
      globalThis.fetch = mock.fetchImpl;

      const res = await worker.fetch(
        makeReportRequest(
          {
            lat: 12.3,
            lon: 45.6,
            kind,
            addonId: "beamng-earth-autodrive-fixes",
            addonVersion: "0.1.0",
            earthVersion: "1.10.1-beta.dev.574",
            summary: `AutoDrive ${kind} check`,
            experimentalFlags: ["exp_overtake_v2", "C:\\" + "Users\\Alice\\flag.txt"],
            drivingTelemetry: {
              autodrive: { active: true, remainingM: 412.5, nilWps: 0 },
              roadEdge: { oneway: false, lanes: 2, halfM: 3.5, latOffM: 0.42, limitMs: 22.35 },
              tune: { speedMph: 50, mode: "normal", aggression: 0.5, pass: true },
              overtake: { active: true, blocked: "oncoming", trace: "/" + "Users/bob/trace.lua" },
              nearbyTraffic: [
                { aheadM: 34.2, sideM: -1.8, speedMs: 14.1, state: "follow", alpha: 1 },
              ],
            },
          },
          { "CF-Connecting-IP": "198.51.100.140" }
        ),
        dualEnv
      );
      assert.equal(res.status, 201, `expected 201 for kind=${kind}`);
      const resBody = await res.json();
      assert.ok(resBody.issueUrl.startsWith(`https://github.com/${autodriveSlug}/issues/`));

      // Every GitHub API call MUST hit AUTODRIVE_GITHUB_REPO, NEVER GITHUB_REPO.
      assert.ok(mock.calls.length >= 4);
      for (const call of mock.calls) {
        assert.ok(
          call.pathname.startsWith(`/repos/${autodriveSlug}/`),
          `unexpected repo route: ${call.pathname}`
        );
      }

      const treeCall = mock.calls.find((c) => c.pathname.endsWith("/git/trees"));
      const archivedRaw = treeCall.body.tree[0].content;
      const archived = JSON.parse(archivedRaw);
      assert.equal(archived.kind, kind);
      assert.equal(archived.addonId, "beamng-earth-autodrive-fixes");
      assert.equal(archived.drivingTelemetry.autodrive.active, true);
      assert.equal(archived.drivingTelemetry.overtake.trace, "[REDACTED_PATH]");
      assert.deepEqual(archived.experimentalFlags, ["exp_overtake_v2", "[REDACTED_PATH]"]);
      assert.equal(archivedRaw.includes("Alice"), false);
      assert.equal(archivedRaw.includes("bob"), false);

      const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
      assert.deepEqual(issueCall.body.labels, ["user-report", kind]);
      assert.ok(issueCall.body.body.includes("| Addon ID | `beamng-earth-autodrive-fixes` |"));
      assert.ok(issueCall.body.body.includes("## Driving Telemetry"));
      assert.ok(issueCall.body.body.includes('"remainingM": 412.5'));
    }

    // Bridge, Rail & Tunnel Fixes reports continue routing exclusively to GITHUB_REPO.
    resetRateLimiter();
    const brfMock = createGitHubMock({ branchExists: true });
    globalThis.fetch = brfMock.fetchImpl;
    const brfRes = await worker.fetch(
      makeReportRequest(
        {
          lat: 12.3,
          lon: 45.6,
          kind: "tunnel",
          addonId: "beamng-earth-bridge-rail-fixes",
        },
        { "CF-Connecting-IP": "198.51.100.142" }
      ),
      dualEnv
    );
    assert.equal(brfRes.status, 201);
    for (const call of brfMock.calls) {
      assert.ok(call.pathname.startsWith(`/repos/${DEFAULT_ENV.GITHUB_REPO}/`));
    }

    // Regression guard: when AUTODRIVE_GITHUB_REPO returns 403 or 404, return 502 cleanly
    // and NEVER fall back or open an issue in GITHUB_REPO!
    for (const failStatus of [403, 404]) {
      resetRateLimiter();
      const failCalls = [];
      globalThis.fetch = async (input, init = {}) => {
        const u = new URL(typeof input === "string" ? input : input.url);
        failCalls.push({ method: (init.method || "GET").toUpperCase(), pathname: u.pathname });
        return new Response(JSON.stringify({ message: "Forbidden or Private" }), {
          status: failStatus,
          headers: { "Content-Type": "application/json" },
        });
      };

      const failRes = await worker.fetch(
        makeReportRequest(
          {
            lat: 12.3,
            lon: 45.6,
            kind: "autodrive",
            addonId: "beamng-earth-autodrive-fixes",
          },
          { "CF-Connecting-IP": "198.51.100.143" }
        ),
        dualEnv
      );
      assert.equal(failRes.status, 502, `expected 502 on upstream ${failStatus}`);
      const failBody = await failRes.json();
      assert.equal(failBody.ok, false);
      assert.equal(failBody.upstreamStatus, failStatus);
      assert.equal(
        failCalls.some((c) => c.pathname.startsWith(`/repos/${DEFAULT_ENV.GITHUB_REPO}/`)),
        false,
        "must never touch GITHUB_REPO when AUTODRIVE_GITHUB_REPO fails"
      );
    }

    // Regression guard: when AUTODRIVE_GITHUB_REPO is unset, return 503 cleanly (0 GitHub calls)
    // across addonId, truncated option id, autodrive-only kinds, and fallback nearest.addonId.
    const unconfiguredCalls = [];
    globalThis.fetch = async (input) => {
      unconfiguredCalls.push(String(input));
      throw new Error("should not call GitHub when AUTODRIVE_GITHUB_REPO is unset");
    };
    for (const tafPayload of [
      { lat: 12.3, lon: 45.6, kind: "other", addonId: "beamng-earth-autodrive-fixes" },
      { lat: 12.3, lon: 45.6, kind: "road", addonId: "beamng-earth-traffic-and-autod" },
      { lat: 12.3, lon: 45.6, kind: "autodrive" },
      { lat: 12.3, lon: 45.6, kind: "road", nearest: { addonId: "beamng-earth-autodrive-fixes" } },
    ]) {
      resetRateLimiter();
      const unconfRes = await worker.fetch(
        makeReportRequest(tafPayload, { "CF-Connecting-IP": "198.51.100.144" }),
        DEFAULT_ENV
      );
      assert.equal(unconfRes.status, 503);
      const unconfBody = await unconfRes.json();
      assert.equal(unconfBody.ok, false);
      assert.match(unconfBody.error, /AutoDrive collector GitHub repository is not configured/);
    }
    assert.equal(unconfiguredCalls.length, 0);

    // Reject malformed drivingTelemetry, experimentalFlags, or Bridge Fixes fields with 400.
    for (const badPayload of [
      { lat: 12.3, lon: 45.6, kind: "autodrive", drivingTelemetry: ["not-an-object"] },
      { lat: 12.3, lon: 45.6, kind: "autodrive", experimentalFlags: "not-an-array" },
      { lat: 12.3, lon: 45.6, kind: "autodrive", experimentalFlags: [123] },
      { lat: 12.3, lon: 45.6, kind: "bridge", bridgeFixesInstalled: "yes" },
      { lat: 12.3, lon: 45.6, kind: "bridge", bridgeFixesState: "enabled" },
      { lat: 12.3, lon: 45.6, kind: "bridge", bridgeFixesState: 123 },
      { lat: 12.3, lon: 45.6, kind: "bridge", bridgeFixesVersion: 123 },
      { lat: 12.3, lon: 45.6, kind: "bridge", sourceMod: false },
    ]) {
      resetRateLimiter();
      const badRes = await worker.fetch(makeReportRequest(badPayload), dualEnv);
      assert.equal(badRes.status, 400);
    }
  });

  it("routes Bridge/Rail/Tunnel/Road reports deterministically between GITHUB_REPO and BASE_GITHUB_REPO, including hwTraffic", async () => {
    const addonSlug = "CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes";
    const baseSlug = "CodeWMLandfill/BeamNG-Earth-Base-Bridge-Reports";
    const autodriveSlug = "CodeWMLandfill/BeamNG-Earth-Traffic-and-AutoDrive-Fixes";
    const triEnv = {
      ...DEFAULT_ENV,
      GITHUB_REPO: addonSlug,
      BASE_GITHUB_REPO: baseSlug,
      AUTODRIVE_GITHUB_REPO: autodriveSlug,
    };

    // Unit checks on deterministic predicates
    assert.equal(hasBridgeFixesActive({ bridgeFixesInstalled: true, bridgeFixesState: "active" }), true);
    assert.equal(hasBridgeFixesActive({ bridgeFixesInstalled: true, bridgeFixesState: "unknown" }), true);
    assert.equal(hasBridgeFixesActive({ bridgeFixesInstalled: true }), true);
    assert.equal(hasBridgeFixesActive({ addonId: "beamng-earth-bridge-rail-fixes" }), true);
    assert.equal(
      hasBridgeFixesActive({ addonId: "beamng-earth-bridge-rail-fixes", bridgeFixesInstalled: false }),
      false
    );
    assert.equal(
      hasBridgeFixesActive({ bridgeFixesInstalled: true, bridgeFixesState: "installed_disabled" }),
      false
    );
    assert.equal(
      hasBridgeFixesActive({ bridgeFixesInstalled: true, bridgeFixesState: "not_installed" }),
      false
    );
    assert.equal(hasBridgeFixesActive({ bridgeFixesInstalled: false, bridgeFixesState: "not_installed" }), false);
    assert.equal(hasBridgeFixesActive({ addonId: "hwTraffic", sourceMod: "hwTraffic" }), false);
    assert.equal(hasBridgeFixesActive({ kind: "bridge" }), false);

    for (const infraKind of ["bridge", "rail", "tunnel", "road"]) {
      assert.equal(
        isAutodriveReport({
          kind: infraKind,
          sourceMod: "hwTraffic",
          addonId: "hwTraffic",
          drivingTelemetry: { speedMph: 62 },
        }),
        false,
        `hwTraffic ${infraKind} report must never be classified as AutoDrive`
      );
    }

    // End-to-end routing matrix across Bridge Fixes active vs base-game / installed_disabled
    const routingCases = [
      {
        name: "hwTraffic base-game bridge report (with drivingTelemetry)",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "bridge",
          addonId: "hwTraffic",
          sourceMod: "hwTraffic",
          bridgeFixesInstalled: false,
          bridgeFixesState: "not_installed",
          drivingTelemetry: { speedMs: 22.1 },
          summary: "Deck step on base-game bridge",
        },
        expectedRepo: baseSlug,
        expectedLabels: ["user-report", "bridge", "base-game-no-bridge-fixes", "source:hwTraffic"],
        expectedInstalledRow: "| Bridge Fixes Installed | `false` |",
        expectedStateRow: "| Bridge Fixes State | `not_installed` |",
      },
      {
        name: "hwTraffic road report with Bridge Fixes installed_disabled -> BASE_GITHUB_REPO",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "road",
          addonId: "hwTraffic",
          sourceMod: "hwTraffic",
          bridgeFixesInstalled: true,
          bridgeFixesState: "installed_disabled",
          bridgeFixesVersion: "0.6.10",
        },
        expectedRepo: baseSlug,
        expectedLabels: ["user-report", "road", "base-game-no-bridge-fixes", "source:hwTraffic"],
        expectedInstalledRow: "| Bridge Fixes Installed | `true` |",
        expectedStateRow: "| Bridge Fixes State | `installed_disabled` |",
      },
      {
        name: "hwTraffic tunnel report with Bridge Fixes active -> GITHUB_REPO",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "tunnel",
          addonId: "hwTraffic",
          sourceMod: "hwTraffic",
          bridgeFixesInstalled: true,
          bridgeFixesState: "active",
          bridgeFixesVersion: "0.6.10",
        },
        expectedRepo: addonSlug,
        expectedLabels: ["user-report", "tunnel", "with-bridge-fixes", "source:hwTraffic"],
        expectedInstalledRow: "| Bridge Fixes Installed | `true` |",
        expectedStateRow: "| Bridge Fixes State | `active` |",
      },
      {
        name: "hwTraffic rail report without bridgeFixesInstalled -> BASE_GITHUB_REPO",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "rail",
          addonId: "hwTraffic",
          sourceMod: "hwTraffic",
        },
        expectedRepo: baseSlug,
        expectedLabels: ["user-report", "rail", "base-game-no-bridge-fixes", "source:hwTraffic"],
        expectedInstalledRow: "| Bridge Fixes Installed | `false` |",
        expectedStateRow: null,
      },
      {
        name: "Bridge Fixes add-on active report -> GITHUB_REPO",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "bridge",
          addonId: "beamng-earth-bridge-rail-fixes",
          sourceMod: "bridge-rail-fixes",
          bridgeFixesInstalled: true,
          bridgeFixesState: "active",
          bridgeFixesVersion: "0.6.10 C:/" + "Users/Alice/secret.txt",
        },
        expectedRepo: addonSlug,
        expectedLabels: ["user-report", "bridge", "with-bridge-fixes", "source:bridge-rail-fixes"],
        expectedInstalledRow: "| Bridge Fixes Installed | `true` |",
        expectedStateRow: "| Bridge Fixes State | `active` |",
      },
      {
        name: "Bridge Fixes add-on reporter-only (applyBridgeRailFixes=false) -> BASE_GITHUB_REPO",
        payload: {
          lat: 12.3,
          lon: 45.6,
          kind: "bridge",
          addonId: "beamng-earth-bridge-rail-fixes",
          sourceMod: "bridge-rail-fixes",
          bridgeFixesInstalled: false,
          bridgeFixesState: "installed_disabled",
          bridgeFixesVersion: "0.6.10",
        },
        expectedRepo: baseSlug,
        expectedLabels: ["user-report", "bridge", "base-game-no-bridge-fixes", "source:bridge-rail-fixes"],
        expectedInstalledRow: "| Bridge Fixes Installed | `false` |",
        expectedStateRow: "| Bridge Fixes State | `installed_disabled` |",
      },
    ];

    for (const tc of routingCases) {
      resetRateLimiter();
      const mock = createGitHubMock({ branchExists: true });
      globalThis.fetch = mock.fetchImpl;

      const res = await worker.fetch(
        makeReportRequest(tc.payload, { "CF-Connecting-IP": "198.51.100.160" }),
        triEnv
      );
      assert.equal(res.status, 201, `failed case: ${tc.name}`);
      const body = await res.json();
      assert.ok(
        body.issueUrl.startsWith(`https://github.com/${tc.expectedRepo}/issues/`),
        `wrong issueUrl for ${tc.name}: ${body.issueUrl}`
      );
      for (const call of mock.calls) {
        assert.ok(
          call.pathname.startsWith(`/repos/${tc.expectedRepo}/`),
          `unexpected repo hit for ${tc.name}: ${call.pathname}`
        );
        assert.equal(
          call.pathname.startsWith(`/repos/${autodriveSlug}/`),
          false,
          `must never hit AUTODRIVE_GITHUB_REPO for ${tc.name}`
        );
      }

      const issueCall = mock.calls.find((c) => c.pathname.endsWith("/issues"));
      assert.deepEqual(issueCall.body.labels, tc.expectedLabels, `labels mismatch for ${tc.name}`);
      assert.ok(issueCall.body.body.includes(tc.expectedInstalledRow));
      if (tc.expectedStateRow) {
        assert.ok(issueCall.body.body.includes(tc.expectedStateRow));
      }
      assert.equal(issueCall.body.body.includes("Alice"), false);
    }

    // Regression guard: when BASE_GITHUB_REPO is unset, base-game report returns 503 cleanly (0 GitHub calls)
    resetRateLimiter();
    const envWithoutBase = {
      GITHUB_TOKEN: DEFAULT_ENV.GITHUB_TOKEN,
      GITHUB_REPO: addonSlug,
      AUTODRIVE_GITHUB_REPO: autodriveSlug,
      REPORTS_BRANCH: "reports",
    };
    const noBaseCalls = [];
    globalThis.fetch = async (input) => {
      noBaseCalls.push(String(input));
      throw new Error("must not call GitHub when BASE_GITHUB_REPO is unset");
    };
    const noBaseRes = await worker.fetch(
      makeReportRequest(
        {
          lat: 12.3,
          lon: 45.6,
          kind: "bridge",
          addonId: "hwTraffic",
          sourceMod: "hwTraffic",
          bridgeFixesInstalled: false,
          bridgeFixesState: "not_installed",
        },
        { "CF-Connecting-IP": "198.51.100.165" }
      ),
      envWithoutBase
    );
    assert.equal(noBaseRes.status, 503);
    const noBaseBody = await noBaseRes.json();
    assert.match(noBaseBody.error, /Base collector GitHub repository is not configured/);
    assert.equal(noBaseCalls.length, 0);
  });
});
