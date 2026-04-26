import express from 'express';
import { exec } from 'child_process';
import fs from 'fs'
const router = express.Router();

router.get('/', (req, res) => {
    res.render('index', { result: null });
});

router.post('/route', (req, res) => {
    const prompt = req.body.prompt;

    // ⚠️ Escape quotes to avoid breaking command
    const safePrompt = prompt.replace(/"/g, '\\"');

    const command = `PYTHONPATH=../src python -c "from prompt_router.decision_engine import decide_model; import json; print(json.dumps(decide_model(\\"${safePrompt}\\")))"`;

    exec(
        `python -c "from prompt_router.decision_engine import decide_model; import json; print(json.dumps(decide_model(\\"${safePrompt}\\")))"`,
        {
            cwd: "../",
            env: { ...process.env, PYTHONPATH: "src" } },
        (error, stdout, stderr) => {
          if (error) {
            return res.render('index', { result: { error: error.message } });
          }
      
          try {
            const result = JSON.parse(stdout);
            res.render('index', { result });
          } catch (err) {
            res.render('index', { result: { error: 'Parsing error', raw: stdout } });
          }
        }
      );
});

router.get('/history', (req, res) => {

    try {
        const data = JSON.parse(fs.readFileSync('../data/context_store.json'));
        res.json(data);
    } catch (err) {
        res.json([]);
    }
});

export default router;