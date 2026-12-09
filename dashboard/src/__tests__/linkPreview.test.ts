// @vitest-environment node
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

// ------------------------------------------------------------
// Link preview — the tags in index.html that decide what people
// see when the site's link is pasted into email, Slack, LinkedIn
// or a messaging app.
//
// For outreach, this preview is often the first impression: the
// card shows up before anyone clicks. These tags live in plain
// HTML that no component renders, so nothing else would notice
// if they went missing.
// ------------------------------------------------------------

const html = readFileSync(resolve(__dirname, '../../index.html'), 'utf-8')

const meta = (attr: 'name' | 'property', key: string): string | undefined =>
  html.match(new RegExp(`<meta\\s+${attr}="${key}"\\s+content="([^"]*)"`))?.[1]

describe('link preview', () => {
  it('names the project in the browser tab', () => {
    expect(html).toMatch(/<title>Global Freshwater Intelligence Project[^<]*<\/title>/)
  })

  it('gives search engines and link cards the same one-sentence summary', () => {
    // Previews cut off around 150-200 characters, so the summary has to make
    // sense on its own and stay short.
    const description = meta('name', 'description')
    expect(description).toBeTruthy()
    expect(description!.length).toBeLessThanOrEqual(200)
    expect(meta('property', 'og:description')).toBe(description)
  })

  it('shows a large picture in the card, from a file the site actually serves', () => {
    // Link scrapers do not run the page, and they do not resolve relative
    // paths reliably, so the image URL must be absolute. The file itself lives
    // in public/, which Vite copies to the site root unchanged.
    const image = meta('property', 'og:image')
    expect(image).toMatch(/^https:\/\/mtgiguere\.github\.io\/global_freshwater_intelligence_project\/[\w-]+\.png$/)
    const file = image!.split('/').pop()!
    expect(existsSync(resolve(__dirname, '../../public', file))).toBe(true)
    expect(meta('name', 'twitter:card')).toBe('summary_large_image')
  })

  it('uses the project water drop as the tab icon, not the build tool logo', () => {
    // The Vite template ships a purple lightning-bolt favicon (#863bff). The
    // project mark is the light-blue drop from the site header (#7fb8e6).
    const icon = readFileSync(resolve(__dirname, '../../public/favicon.svg'), 'utf-8')
    expect(icon).not.toContain('#863bff')
    expect(icon).toContain('#7fb8e6')
  })
})
