#!/usr/bin/with-contenv bash
# Tell Wazuh to read the detector's events (only once).
conf=/var/ossec/etc/ossec.conf
grep -q xdr_events.json "$conf" || cat /xdr-config/localfile.xml >> "$conf"
