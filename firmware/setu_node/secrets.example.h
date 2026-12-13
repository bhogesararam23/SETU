/*
 * Copy to secrets.h (git-ignored) and fill in. Nothing here is a default you
 * can ship: every value is per-site or per-node.
 *
 *   DEVICE_TOKEN  `setu provision-node <NODE_ID>` on the server prints it.
 *   ROOT_CA_PEM   The root certificate of the server's TLS chain, so the node
 *                 verifies who it is talking to. `openssl s_client -showcerts
 *                 -connect HOST:443` and take the last certificate in the chain.
 */
#ifndef SETU_SECRETS_H
#define SETU_SECRETS_H

#define WIFI_SSID      "SETU-FIELD"
#define WIFI_PASS      "change-me"
#define SERVER_HOST    "setu.example.gov.in"
#define SERVER_PORT    443
#define INGEST_PATH    "/api/v1/ingest"
#define NODE_ID        "rajkot-00"
#define DEVICE_TOKEN   "0000000000000000000000000000000000000000"

static const char ROOT_CA_PEM[] = R"PEM(
-----BEGIN CERTIFICATE-----
REPLACE-WITH-THE-ROOT-CERTIFICATE-OF-YOUR-SERVER
-----END CERTIFICATE-----
)PEM";

#endif
