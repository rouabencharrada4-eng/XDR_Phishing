param([Parameter(Mandatory)][string]$url)
$api = "http://127.0.0.1:8000"
$domain = ([uri]$url).Host

# forget an old block so the model is asked again
try { Invoke-RestMethod "$api/blocklist/$domain" -Method Delete | Out-Null } catch {}

$html = [string](Invoke-WebRequest $url -UseBasicParsing).Content
$json = @{ html = $html; url = $url } | ConvertTo-Json
$r = Invoke-RestMethod "$api/analyze" -Method Post -ContentType "application/json" -Body ([Text.Encoding]::UTF8.GetBytes($json))

$r | Select-Object domain, risk_score, action, reasons | Format-List
$r.explanation | Format-Table -AutoSize