# run_tests.ps1
# Sends test pages to the running API (http://127.0.0.1:8000) and prints a summary.

Set-Location $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$api = "http://127.0.0.1:8000"
$results = @()

# Send one page to the API and keep the result
function Test-Page($name, $expected, $html, $url) {
    $json = @{ html = $html; url = $url } | ConvertTo-Json
    $r = Invoke-RestMethod -Uri "$api/analyze" -Method Post -ContentType "application/json" `
        -Body ([Text.Encoding]::UTF8.GetBytes($json))
    $script:results += [pscustomobject]@{
        Test = $name; Expected = $expected; Score = $r.risk_score; Action = $r.action
    }
}

# Start without Wikipedia on the whitelist, so the test can be repeated
try { Invoke-RestMethod -Uri "$api/whitelist/www.wikipedia.org" -Method Delete | Out-Null } catch {}

# 1. The two sample pages of the project
Test-Page "sample suspicious" "phishing" ([string](Get-Content "samples\suspicious_login.html" -Raw)) "http://login.example.test"
Test-Page "sample legitimate" "legitimate" ([string](Get-Content "samples\legitimate_page.html" -Raw)) "http://shop.example.test"

# 2. Handmade pages
New-Item -ItemType Directory -Force "samples\extra" | Out-Null
$text = "<p>Our team is available every day to help you with your account, your orders and your questions.</p>" * 25

$pages = [ordered]@{
    "fake-bank"      = '<title>Bank login</title><h1>Verify your bank account</h1><form action="check.php" method="post"><input name="user"><input type="password" name="pass"><button>Verify</button></form><a href="#">Help</a>'
    "fake-mail"      = '<title>Webmail</title><h1>Your mailbox is full. Login now</h1><form action="save.php" method="post"><input type="email" name="email"><input type="password" name="pass"><button>Login</button></form><a href="#">Privacy</a><a href="#">Terms</a>'
    "fake-parcel"    = '<title>Parcel</title><h1>Confirm your payment to receive your parcel</h1><form action="pay.php" method="post"><input name="card"><input name="expiry"><input type="hidden" name="id" value="1"><button>Pay</button></form>'
    "normal-login"   = '<title>Member area</title><nav><a href="/">Home</a><a href="/about">About</a><a href="/contact">Contact</a></nav><h1>Sign in</h1><form action="/session" method="post"><input name="user"><input type="password" name="pass"><button>Sign in</button></form>'
    "normal-contact" = '<title>Contact us</title><nav><a href="/">Home</a><a href="/shop">Shop</a></nav><h1>Contact us</h1><form action="contact.php" method="post"><input name="name"><textarea name="message"></textarea><button>Send</button></form>'
    "normal-blog"    = '<title>Cooking blog</title><nav><a href="/">Home</a><a href="/recipes">Recipes</a></nav><h1>My favourite soups</h1><ul><li><a href="/soup-1">Lentil soup</a></li><li><a href="/soup-2">Tomato soup</a></li></ul>'
}

foreach ($name in $pages.Keys) {
    $html = "<!DOCTYPE html><html><body>" + $pages[$name] + $text + "</body></html>"
    Set-Content "samples\extra\$name.html" $html
    $expected = if ($name -like "fake-*") { "phishing" } else { "legitimate" }
    Test-Page $name $expected $html "http://$name.example.test"
}

# 3. Real legitimate sites
$sites = "https://www.wikipedia.org", "https://www.python.org", "https://github.com/login", "https://www.bbc.com"

foreach ($site in $sites) {
    try {
        $html = [string](Invoke-WebRequest -Uri $site -UseBasicParsing).Content
        Test-Page $site "legitimate" $html $site
    } catch {
        Write-Host "$site failed: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

# 4. Whitelist test: Wikipedia must no longer be blocked
try {
    $body = @{ domain = "www.wikipedia.org" } | ConvertTo-Json
    Invoke-RestMethod -Uri "$api/whitelist" -Method Post -ContentType "application/json" -Body $body | Out-Null
    $html = [string](Invoke-WebRequest -Uri "https://www.wikipedia.org" -UseBasicParsing).Content
    Test-Page "wikipedia (whitelisted)" "legitimate" $html "https://www.wikipedia.org"
} catch {
    Write-Host "Whitelist test failed: $($_.Exception.Message)" -ForegroundColor Yellow
}

# Summary
$results | Format-Table -AutoSize