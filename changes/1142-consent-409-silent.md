- The question "may this be downloaded?" no longer writes a red 409 error to the browser console and the server log:
  the app asks for it with a header and the server answers 200 with `X-Consent-Needed`; other clients still get 409.
