// Analysis tab: pick trained data sets (click = select, double-click = deselect), build the Training / Testing report.
"use strict";
Vue.createApp({
  data() {
    return { cases: [], selected: [], variants: true, infer: true, curves: true, trainLabel: "", testLabel: "", busy: false, error: "", report: null };
  },
  async mounted() { await this.load(); },
  methods: {
    async load() {
      try {
        this.cases = (await ESC.api(`/analysis/cases?variants=${this.variants}`)).cases;
        const names = this.cases.map((c) => c.case);
        this.selected = this.selected.filter((c) => names.includes(c));
        this.error = "";
      } catch (e) { this.error = e.message; }
    },
    select(name) { if (!this.selected.includes(name)) this.selected.push(name); },
    deselect(name) { this.selected = this.selected.filter((c) => c !== name); },
    async build() {
      this.busy = true;
      this.report = null;
      try {
        this.report = await ESC.api("/analysis/report", {
          json: { cases: this.selected, variants: this.variants, infer: this.infer, curves: this.curves,
                  train_label: this.trainLabel, test_label: this.testLabel } });
        this.error = "";
        await this.load();
      } catch (e) { this.error = e.message; }
      this.busy = false;
    },
  },
}).mount("#app");