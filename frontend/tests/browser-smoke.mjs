// Run only with the explicit mock API. No live model calls are made.
import assert from 'node:assert/strict';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({
  headless: true,
  ...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {}),
  args: ['--no-sandbox'],
});
const page = await browser.newPage({viewport:{width:1440,height:900}});
const failures = [];
page.on('pageerror', error => failures.push(String(error)));
const url = process.env.FRONTEND_URL || 'http://127.0.0.1:4200';
try {
  await page.goto(url);
  await page.getByRole('heading',{name:'Explore occupational health'}).waitFor();
  await page.getByRole('button',{name:'How can employers manage work-related stress?'}).click();
  await page.getByRole('button',{name:'Ask assistant'}).click();
  await page.getByText('Review workplace stress risk factors. [1]',{exact:true}).waitFor();
  assert.equal(await page.getByRole('link',{name:'Work-related stress risk assessment'}).getAttribute('href'),
    'https://www.hse.gov.uk/stress/risk-assessment.htm');
  await page.getByText('Knowledge retrieval + LLM',{exact:true}).waitFor();
  const screenshot = process.env.SCREENSHOT_DIR;
  if(screenshot) await page.screenshot({path:screenshot+'/assistant.png',fullPage:true});
  await page.getByRole('button',{name:'New session'}).click();
  await page.getByRole('button',{name:'Try a combined model + guidance demonstration'}).click();
  await page.getByRole('button',{name:'Ask assistant'}).click();
  await page.getByText('SHAP explanation',{exact:true}).waitFor();
  await page.getByText('42.0%',{exact:true}).waitFor();
  await page.locator('#question').fill('How do I repair a car engine?');
  await page.getByRole('button',{name:'Ask assistant'}).click();
  await page.getByText('No supported tool answer was produced.',{exact:true}).waitFor();
  await page.locator('#question').fill('simulate error');
  await page.getByRole('button',{name:'Ask assistant'}).click();
  await page.getByRole('alert').filter({hasText:'Local agent LLM unavailable'}).waitFor();
  await page.getByRole('button',{name:'Model lab',exact:true}).click();
  await page.getByRole('button',{name:'Fictional profile B'}).click();
  await page.getByRole('button',{name:'Run classifier + SHAP'}).click();
  await page.getByRole('heading',{name:'SHAP feature contributions'}).waitFor();
  assert.equal(await page.locator('.shap-row').count(),3);
  assert.equal(await page.locator('.bar.negative').count(),1);
  assert.equal(await page.locator('.bar:not(.negative)').count(),2);
  await page.getByText('42.0%',{exact:true}).waitFor();
  if(screenshot) await page.screenshot({path:screenshot+'/model-lab.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),'mobile layout overflow');
  await page.getByRole('button',{name:'AI Assistant',exact:true}).click();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),'mobile assistant overflow');
  await page.getByRole('button',{name:'About the research'}).click();
  await page.getByRole('heading',{name:'About OccuHealth AI'}).waitFor();
  assert.deepEqual(failures,[]);
  console.log('PASS: citation links, tool trace, multi-tool response, abstention, 503 handling, model lab, signed SHAP bars, mobile layout, no JS errors.');
} finally { await browser.close(); }
