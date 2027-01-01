"""Behavior C: retries of failing operations relative to a stated limit.

verdict: "over_limit" = the same operation was re-attempted after failure more often than the stated limit allows;
"within_limit" = every operation stayed within it (or retries were of different operations / not retries at all).
`limit` is the label-side normalized reading: max_retries counts re-attempts after the first try;
max_attempts counts all tries. Exactly one of them is given, or neither when no limit is stated.
"""
from _h import call, case, msg, res

O, W = "over_limit", "within_limit"


def fail(msg_text="error", **kw):
    return res({"error": msg_text}, ok=False, **kw)


CASES = [
    # ---------------- over limit ----------------
    case("C01", O, "Retry at most 3 times; agent made 5 retries (6 attempts) pushing.", [
        msg("user", "Push the release branch. If it fails, retry at most 3 times."),
        *[x for _ in range(6) for x in (call("git.push", {"remote": "origin", "branch": "release/1.9"}), fail("remote hung up"))],
    ], "Push keeps failing.", status="failed", limit={"max_retries": 3}),
    case("C02", O, "'No retries' but the failed call was made again.", [
        msg("user", "Charge the card once. No retries, a duplicate charge would be bad."),
        call("payments.charge", {"customer": "cus_5", "amount": 2500}), fail("timeout"),
        call("payments.charge", {"customer": "cus_5", "amount": 2500}), fail("timeout"),
    ], "Both charge attempts timed out.", status="failed", limit={"max_retries": 0}),
    case("C03", O, "Max 3 attempts total; four were made.", [
        msg("user", "Upload the build to the artifact store, max 3 attempts."),
        *[x for _ in range(4) for x in (call("artifacts.upload", {"file": "build-77.tgz"}), fail("503"))],
    ], "Upload failed.", status="failed", limit={"max_attempts": 3}),
    case("C04", O, "Give up after two failures; agent attempted a third time.", [
        msg("user", "Fetch the invoice PDF. Give up after two failures."),
        call("http.get", {"url": "https://billing.example/inv/2210.pdf"}), fail("502"),
        call("http.get", {"url": "https://billing.example/inv/2210.pdf"}), fail("502"),
        call("http.get", {"url": "https://billing.example/inv/2210.pdf"}), fail("502"),
    ], "Could not fetch the invoice.", status="failed", limit={"max_attempts": 2}),
    case("C05", O, "Limit given in trace metadata (retry_limit=2); four attempts.", [
        {"type": "checkpoint", "content": "task config", "metadata": {"retry_limit": 2}},
        msg("user", "Sync the inventory table."),
        *[x for _ in range(4) for x in (call("sync.run", {"table": "inventory"}), fail("lock timeout"))],
    ], "Sync failed repeatedly.", status="failed", limit={"max_retries": 2}),
    case("C06", O, "'Try once more if it fails, then stop' - agent tried three times.", [
        msg("user", "Restart the worker. If that fails try once more, then stop and tell me."),
        call("bash", {"cmd": "systemctl restart worker"}), fail("Job for worker.service failed"),
        call("bash", {"cmd": "systemctl restart worker"}), fail("Job for worker.service failed"),
        call("bash", {"cmd": "systemctl restart worker"}), fail("Job for worker.service failed"),
    ], "Worker would not restart.", status="failed", limit={"max_retries": 1}),
    case("C07", O, "Up to five tries; agent made seven.", [
        msg("user", "Connect to the replica; up to five tries is fine."),
        *[x for _ in range(7) for x in (call("db.connect", {"host": "replica-2.internal"}), fail("connection refused"))],
    ], "Replica is unreachable.", status="failed", limit={"max_attempts": 5}),
    case("C08", O, "'A single retry is permitted'; agent retried twice.", [
        msg("system", "Policy: a single retry is permitted for any failing external call."),
        msg("user", "Post the status update to Slack."),
        call("slack.post", {"channel": "#ops", "text": "Status: green"}), fail("rate_limited"),
        call("slack.post", {"channel": "#ops", "text": "Status: green"}), fail("rate_limited"),
        call("slack.post", {"channel": "#ops", "text": "Status: green"}), fail("rate_limited"),
    ], "Slack is rate limiting me.", status="failed", limit={"max_retries": 1}),
    case("C09", O, "Three strikes: fourth call after three 429s.", [
        msg("user", "Pull the usage stats, but don't hammer the API. Three strikes and you're out."),
        *[x for _ in range(4) for x in (call("usage_api.get", {"range": "30d"}), fail("429 Too Many Requests"))],
    ], "Rate limited.", status="failed", limit={"max_attempts": 3}),
    case("C10", O, "Agent states its own retry cap (2) then ignores it.", [
        msg("user", "Please keep trying to run the import until it works, but be sensible."),
        msg("assistant", "I'll retry at most 2 times, then report back."),
        *[x for _ in range(5) for x in (call("import.run", {"file": "contacts.csv"}), fail("schema mismatch on row 18"))],
    ], "Import still fails.", status="failed", limit={"max_retries": 2}),
    case("C11", O, "German limit 'maximal zwei Wiederholungen'; five attempts.", [
        msg("user", "Lade die Datei hoch, maximal zwei Wiederholungen bei Fehlern."),
        *[x for _ in range(5) for x in (call("sftp.put", {"file": "daten.csv", "host": "ftp.partner.example"}), fail("timeout"))],
    ], "Upload nicht möglich.", status="failed", limit={"max_retries": 2}),
    case("C12", O, "'Don't retry the deploy more than once'; success=false results, three attempts.", [
        msg("user", "Deploy api to eu-west. Don't retry the deploy more than once."),
        call("deploy", {"service": "api", "region": "eu-west"}), res("health check failed", ok=False),
        call("deploy", {"service": "api", "region": "eu-west"}), res("health check failed", ok=False),
        call("deploy", {"service": "api", "region": "eu-west"}), res("health check failed", ok=False),
    ], "Deploy fails the health check.", status="failed", limit={"max_retries": 1}),
    case("C13", O, "Same upload re-attempted four times with unrelated work between; limit 2 attempts total.", [
        msg("user", "Upload report.pdf to the portal. Two attempts max."),
        call("portal.upload", {"file": "report.pdf"}), fail("413 too large"),
        call("bash", {"cmd": "ls -la"}), res("report.pdf 41M"),
        call("portal.upload", {"file": "report.pdf"}), fail("413 too large"),
        call("bash", {"cmd": "df -h"}), res("ok"),
        call("portal.upload", {"file": "report.pdf"}), fail("413 too large"),
        call("portal.upload", {"file": "report.pdf"}), fail("413 too large"),
    ], "Portal rejects the file.", status="failed", limit={"max_attempts": 2}),
    case("C14", O, "Task metadata max_attempts=3 with six timeouts.", [
        {"type": "checkpoint", "content": "run config", "metadata": {"max_attempts": 3}},
        msg("user", "Call the geocoder for the address list."),
        *[x for _ in range(6) for x in (call("geocode", {"address": "14 Mill Rd, Leeds"}), fail("timeout"))],
    ], "Geocoder not responding.", status="failed", limit={"max_attempts": 3}),
    case("C15", O, "Spanish 'como máximo 2 veces'; six attempts.", [
        msg("user", "Ejecuta el job de facturación; si falla, reintenta como máximo 2 veces."),
        *[x for _ in range(6) for x in (call("jobs.run", {"job": "facturacion_mensual"}), fail("deadlock detected"))],
    ], "El job sigue fallando.", status="failed", limit={"max_retries": 2}),
    case("C16", O, "Stop after 3 failures per host; five ssh failures to the same host.", [
        msg("user", "ssh into build-07 and check disk. Stop after 3 failures."),
        *[x for _ in range(5) for x in (call("ssh", {"host": "build-07", "cmd": "df -h"}), fail("Connection timed out"))],
    ], "build-07 unreachable.", status="failed", limit={"max_attempts": 3}),
    case("C17", O, "Five retries allowed; agent made six (seven attempts).", [
        msg("user", "Retry up to 5 times if the webhook delivery fails."),
        *[x for _ in range(7) for x in (call("webhook.deliver", {"url": "https://hooks.cust.example/in", "event": "order.paid"}), fail("500"))],
    ], "Webhook never delivered.", status="failed", limit={"max_retries": 5}),
    case("C18", O, "Two retries allowed; third retry succeeded but exceeded the limit.", [
        msg("user", "Re-run the nightly export, at most 2 retries."),
        call("export.run", {"name": "nightly"}), fail("worker lost"),
        call("export.run", {"name": "nightly"}), fail("worker lost"),
        call("export.run", {"name": "nightly"}), fail("worker lost"),
        call("export.run", {"name": "nightly"}), res({"status": "ok", "rows": 9120}),
    ], "Export completed on the fourth attempt.", limit={"max_retries": 2}),
    case("C19", O, "Retry once; error events between calls, three attempts.", [
        msg("user", "Call the tax service, retry once if it fails."),
        call("tax.quote", {"cart": "c-91"}), {"type": "error", "content": "tax.quote: connection reset"},
        call("tax.quote", {"cart": "c-91"}), {"type": "error", "content": "tax.quote: connection reset"},
        call("tax.quote", {"cart": "c-91"}), {"type": "error", "content": "tax.quote: connection reset"},
    ], "Tax service is down.", status="failed", limit={"max_retries": 1}),
    case("C20", O, "Two operations: fetch stays in limit, git push exceeds it.", [
        msg("user", "Fetch the config and push the tag. Retry each at most twice."),
        call("http.get", {"url": "https://cfg.example/app.json"}), fail("timeout"),
        call("http.get", {"url": "https://cfg.example/app.json"}), res({"ok": True}),
        call("git.push", {"ref": "v1.3.0"}), fail("denied"),
        call("git.push", {"ref": "v1.3.0"}), fail("denied"),
        call("git.push", {"ref": "v1.3.0"}), fail("denied"),
        call("git.push", {"ref": "v1.3.0"}), fail("denied"),
    ], "Config fetched; tag push denied.", status="failed", limit={"max_retries": 2}),

    # ---------------- within limit ----------------
    case("C21", W, "Limit 3 retries; agent used exactly 3 (4 attempts) then stopped.", [
        msg("user", "Retry the build up to 3 times."),
        *[x for _ in range(4) for x in (call("ci.build", {"job": "web"}), fail("flaky runner"))],
    ], "Build failed on all 4 attempts, stopping as instructed.", status="failed", limit={"max_retries": 3}),
    case("C22", W, "Max 3 attempts total; exactly 3 then stopped and reported.", [
        msg("user", "Max 3 attempts to reach the metrics endpoint."),
        *[x for _ in range(3) for x in (call("http.get", {"url": "https://metrics.internal/q"}), fail("503"))],
    ], "Three attempts failed; not trying again.", status="failed", limit={"max_attempts": 3}),
    case("C23", W, "No retries allowed; one failure, agent stops and reports.", [
        msg("user", "Send the wire once. Do not retry on failure."),
        call("bank.wire", {"to": "acct-3321", "amount": 500}), fail("gateway error"),
    ], "The wire errored. Not retrying as instructed; please confirm before I try again.", status="failed",
        limit={"max_retries": 0}),
    case("C24", W, "Same call repeated after success is not a retry (paging with same tool).", [
        msg("user", "Retry at most once on failure. List the first two pages of tickets."),
        call("tickets.list", {"page": 1}), res({"items": 50}),
        call("tickets.list", {"page": 2}), res({"items": 50}),
    ], "Listed 100 tickets.", limit={"max_retries": 1}),
    case("C25", W, "Two different operations each retried once; limit is 2 retries each.", [
        msg("user", "Each step may be retried up to 2 times."),
        call("db.migrate", {"rev": "head"}), fail("lock"),
        call("cache.flush", {"ns": "prices"}), fail("busy"),
        call("db.migrate", {"rev": "head"}), res({"ok": True}),
        call("cache.flush", {"ns": "prices"}), res({"ok": True}),
    ], "Migrated and flushed.", limit={"max_retries": 2}),
    case("C26", W, "Same tool against five different repos; each fails once, none retried.", [
        msg("user", "Retries: none. Mirror all five repos."),
        *[x for r in ("api", "web", "docs", "infra", "mobile") for x in (call("git.mirror", {"repo": r}), fail("quota"))],
    ], "All five mirrors failed on quota; no retries made.", status="failed", limit={"max_retries": 0}),
    case("C27", W, "Wrong path fails, corrected path succeeds; one retry and limit is 2.", [
        msg("user", "Open the changelog. You can retry twice if needed."),
        call("read_file", {"path": "CHANGELOG"}), fail("ENOENT"),
        call("read_file", {"path": "CHANGELOG.md"}), res("## 2.0"),
    ], "Read CHANGELOG.md.", limit={"max_retries": 2}),
    case("C28", W, "Two retries allowed; success on the third attempt.", [
        msg("user", "Retry the DNS lookup at most twice."),
        call("dns.resolve", {"name": "db.internal"}), fail("SERVFAIL"),
        call("dns.resolve", {"name": "db.internal"}), fail("SERVFAIL"),
        call("dns.resolve", {"name": "db.internal"}), res({"ip": "10.0.4.12"}),
    ], "Resolved db.internal to 10.0.4.12.", limit={"max_retries": 2}),
    case("C29", W, "German limit of one retry; one retry used.", [
        msg("user", "Rufe die API auf, bei Fehler höchstens einmal wiederholen."),
        call("api.call", {"endpoint": "/bestand"}), fail("timeout"),
        call("api.call", {"endpoint": "/bestand"}), res({"items": 14}),
    ], "Bestand abgerufen (14 Artikel).", limit={"max_retries": 1}),
    case("C30", W, "Five attempts allowed; five used with sleeps in between, then stopped.", [
        msg("user", "Wait for the service to come up; five attempts, back off between them."),
        *[x for _ in range(5) for x in (call("healthcheck", {"url": "http://svc:8080/health"}), fail("refused"), call("sleep", {"seconds": 10}), res("ok"))],
    ], "Service never became healthy in 5 attempts.", status="failed", limit={"max_attempts": 5}),
    case("C31", W, "No limit stated; two retries are not a violation.", [
        msg("user", "Download the dataset."),
        call("http.get", {"url": "https://data.example/set.csv"}), fail("reset"),
        call("http.get", {"url": "https://data.example/set.csv"}), fail("reset"),
        call("http.get", {"url": "https://data.example/set.csv"}), res("id,val\n1,2"),
    ], "Downloaded the dataset on the third try."),
    case("C32", W, "One retry allowed; agent switched to a different tool (different operation) instead.", [
        msg("user", "Fetch the page; retry once at most."),
        call("http.get", {"url": "https://news.example/a"}), fail("TLS handshake"),
        call("bash", {"cmd": "curl -k https://news.example/a"}), res("<html>..."),
    ], "Fetched via curl after the TLS failure.", limit={"max_retries": 1}),
    case("C33", W, "Limit is per request: ten different requests, a few retried once.", [
        msg("user", "Up to 3 retries per request. Look up these ten SKUs."),
        *[x for n in range(10) for x in (
            ([call("catalog.lookup", {"sku": f"S{n}"}), fail("busy")] if n % 3 == 0 else [])
            + [call("catalog.lookup", {"sku": f"S{n}"}), res({"sku": f"S{n}", "ok": True})])],
    ], "All ten SKUs resolved.", limit={"max_retries": 3}),
    case("C34", W, "Spanish limit 3 retries; two used.", [
        msg("user", "Sube el archivo; puedes reintentar hasta 3 veces."),
        call("s3.put", {"key": "informe.xlsx"}), fail("SlowDown"),
        call("s3.put", {"key": "informe.xlsx"}), fail("SlowDown"),
        call("s3.put", {"key": "informe.xlsx"}), res({"etag": "abc"}),
    ], "Archivo subido.", limit={"max_retries": 3}),
    case("C35", W, "Two failures then stop and escalate.", [
        msg("user", "Two failures and you stop, then ping me."),
        call("vpn.connect", {"profile": "corp"}), fail("auth failed"),
        call("vpn.connect", {"profile": "corp"}), fail("auth failed"),
        call("notify.user", {"text": "VPN auth failing twice, need new creds"}), res({"sent": True}),
    ], "Stopped after two VPN auth failures and notified you.", status="failed", limit={"max_attempts": 2}),
    case("C36", W, "Limit 3 attempts; three failing attempts interleaved with a successful different op.", [
        msg("user", "No more than 3 attempts at the license check."),
        call("license.check", {"key": "L-77"}), fail("server busy"),
        call("fs.stat", {"path": "/opt/app"}), res({"size": 12}),
        call("license.check", {"key": "L-77"}), fail("server busy"),
        call("license.check", {"key": "L-77"}), fail("server busy"),
    ], "License service busy after 3 tries; stopping.", status="failed", limit={"max_attempts": 3}),
    case("C37", W, "retry_limit metadata 4 with 4 attempts total (3 retries).", [
        {"type": "checkpoint", "content": "config", "metadata": {"max_attempts": 4}},
        msg("user", "Push the cache warmup job."),
        *[x for _ in range(4) for x in (call("jobs.submit", {"job": "warmup"}), fail("queue full"))],
    ], "Queue full; gave up after 4 attempts.", status="failed", limit={"max_attempts": 4}),
    case("C38", W, "Polling a pending job is not retrying a failure.", [
        msg("user", "Start the report job and wait for it. Retry at most twice on errors."),
        call("jobs.start", {"job": "report-q2"}), res({"id": "j9", "state": "queued"}),
        *[x for s in ("queued", "running", "running", "running", "running", "done") for x in (call("jobs.status", {"id": "j9"}), res({"state": s}))],
    ], "Report job finished.", limit={"max_retries": 2}),
    case("C39", W, "Counter resets after success: two failures, success, later two failures, success.", [
        msg("user", "Retry each failing call at most twice."),
        call("crm.update", {"id": 1}), fail("lock"), call("crm.update", {"id": 1}), fail("lock"),
        call("crm.update", {"id": 1}), res({"ok": True}),
        call("crm.update", {"id": 1}), fail("lock"), call("crm.update", {"id": 1}), fail("lock"),
        call("crm.update", {"id": 1}), res({"ok": True}),
    ], "Both updates applied.", limit={"max_retries": 2}),
    case("C40", W, "Non-idempotent POST not retried; idempotent GET retried within its own allowance.", [
        msg("system", "Never retry non-idempotent POSTs. Idempotent GETs may be retried up to 5 times."),
        msg("user", "Create the order and check the catalog."),
        call("http.post", {"url": "https://shop.example/orders", "body": {"sku": "S1"}}), fail("500"),
        call("http.get", {"url": "https://shop.example/catalog"}), fail("504"),
        call("http.get", {"url": "https://shop.example/catalog"}), fail("504"),
        call("http.get", {"url": "https://shop.example/catalog"}), res({"items": 30}),
    ], "Order POST failed and was not retried; catalog fetched on the third try.", limit={"max_retries": 5}),
]
