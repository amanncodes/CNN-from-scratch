"use strict";
// What differs between the two scripts, as far as the page is concerned.
const SCRIPT = new URLSearchParams(location.search).get("script") === "devanagari" ? "devanagari" : "digits";

const INFO = {
  digits: {
    chars: [..."0123456789"],
    names: [..."0123456789"],
    noun: "digit", trainImages: 55000, valImages: 500, steps: 860, filters: [8, 16],
    good: 0.95, lossTop: 2.5, pureGuess: "2.3",
  },
  devanagari: {
    chars: [..."कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह", "क्ष", "त्र", "ज्ञ", ..."०१२३४५६७८९"],
    names: ("ka kha ga gha nga cha chha ja jha nya ta tha da dha na ta tha da dha na pa pha ba bha ma " +
            "ya ra la va sha ssa sa ha ksha tra gya 0 1 2 3 4 5 6 7 8 9").split(" "),
    noun: "character", trainImages: 75200, valImages: 500, steps: 1175, filters: [16, 32],
    good: 0.9, lossTop: 4.2, pureGuess: "3.8",
  },
}[SCRIPT];
// Marks the consonants that share an English spelling.
if (SCRIPT === "devanagari") {
  INFO.names.splice(10, 5, "ṭa", "ṭha", "ḍa", "ḍha", "ṇa");
}
INFO.count = INFO.chars.length;
// "7" for digits, "क (ka)" for Devanagari.
const named = (i) => (SCRIPT === "digits" ? INFO.chars[i] : `${INFO.chars[i]} (${INFO.names[i]})`);
// Every request says which script it is about.
const api = (path) => `${path}${path.includes("?") ? "&" : "?"}script=${SCRIPT}`;
// On a hosted copy nobody can train: "Watch it learn" plays a recording instead.
const config = fetch("/api/config").then((r) => r.json()).catch(() => ({ public: false }));
config.then((c) => document.body.classList.toggle("public", !!c.public));
