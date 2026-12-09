/**
 * ISO 3166-1 numeric → ISO 3166-1 alpha-3 country code lookup table.
 *
 * WHY THIS MAPPING EXISTS
 * The world-atlas npm package (used by Deck.gl to render the 3D globe) bundles the
 * Natural Earth 110m TopoJSON shapefile. In that file, each country feature is
 * identified by its ISO 3166-1 *numeric* code (e.g. feature.id === 4 for
 * Afghanistan). This is the globally stable 3-digit number assigned by the
 * International Organisation for Standardisation.
 *
 * However, all GFIP data — the Master Panel, the FastAPI backend, every hypothesis
 * result, every ML prediction — uses ISO 3166-1 *alpha-3* codes (e.g. "AFG").
 * Alpha-3 codes are human-readable, more widely used in geopolitical datasets, and
 * are the primary key throughout the project.
 *
 * This lookup table bridges the two: when Deck.gl fires a getFillColor or onClick
 * callback with a raw GeoJSON feature, we read feature.id (numeric), look it up
 * here, and get back the alpha-3 code we can use to query the risk index or the API.
 *
 * SOURCE OF THE NUMERIC CODES
 * All codes are ISO 3166-1 numeric, the same identifiers used in the shapefile
 * feature IDs. These codes are an internationally stable standard — they are not
 * reassigned when countries change names or governments. The only time they change
 * is when a country is added to or removed from the ISO 3166 Maintenance Agency's
 * list (e.g. South Sudan was assigned 728 when it became independent in 2011).
 *
 * Coverage: all 249 UN-recognised sovereign states and territories included in the
 * world-atlas 110m shapefile.
 *
 * @module utils/numericToIso3
 */
export const numericToIso3: Record<string, string> = {
  '4':   'AFG', '8':   'ALB', '12':  'DZA', '20':  'AND', '24':  'AGO',
  '28':  'ATG', '32':  'ARG', '36':  'AUS', '40':  'AUT', '31':  'AZE',
  '44':  'BHS', '48':  'BHR', '50':  'BGD', '52':  'BRB', '112': 'BLR',
  '56':  'BEL', '84':  'BLZ', '204': 'BEN', '64':  'BTN', '68':  'BOL',
  '70':  'BIH', '72':  'BWA', '76':  'BRA', '96':  'BRN', '100': 'BGR',
  '854': 'BFA', '108': 'BDI', '132': 'CPV', '116': 'KHM', '120': 'CMR',
  '124': 'CAN', '140': 'CAF', '148': 'TCD', '152': 'CHL', '156': 'CHN',
  '170': 'COL', '174': 'COM', '178': 'COG', '180': 'COD', '188': 'CRI',
  '384': 'CIV', '191': 'HRV', '192': 'CUB', '196': 'CYP', '203': 'CZE',
  '208': 'DNK', '262': 'DJI', '214': 'DOM', '218': 'ECU', '818': 'EGY',
  '222': 'SLV', '226': 'GNQ', '232': 'ERI', '233': 'EST', '231': 'ETH',
  '242': 'FJI', '246': 'FIN', '250': 'FRA', '266': 'GAB', '270': 'GMB',
  '268': 'GEO', '276': 'DEU', '288': 'GHA', '300': 'GRC', '308': 'GRD',
  '320': 'GTM', '324': 'GIN', '624': 'GNB', '328': 'GUY', '332': 'HTI',
  '340': 'HND', '348': 'HUN', '356': 'IND', '360': 'IDN', '364': 'IRN',
  '368': 'IRQ', '372': 'IRL', '376': 'ISR', '380': 'ITA', '388': 'JAM',
  '392': 'JPN', '400': 'JOR', '398': 'KAZ', '404': 'KEN', '296': 'KIR',
  '408': 'PRK', '410': 'KOR', '414': 'KWT', '417': 'KGZ', '418': 'LAO',
  '428': 'LVA', '422': 'LBN', '426': 'LSO', '430': 'LBR', '434': 'LBY',
  '438': 'LIE', '440': 'LTU', '442': 'LUX', '807': 'MKD', '450': 'MDG',
  '454': 'MWI', '458': 'MYS', '462': 'MDV', '466': 'MLI', '470': 'MLT',
  '584': 'MHL', '478': 'MRT', '480': 'MUS', '484': 'MEX', '583': 'FSM',
  '498': 'MDA', '492': 'MCO', '496': 'MNG', '499': 'MNE', '504': 'MAR',
  '508': 'MOZ', '104': 'MMR', '516': 'NAM', '520': 'NRU', '524': 'NPL',
  '528': 'NLD', '554': 'NZL', '558': 'NIC', '562': 'NER', '566': 'NGA',
  '578': 'NOR', '512': 'OMN', '586': 'PAK', '585': 'PLW', '591': 'PAN',
  '598': 'PNG', '600': 'PRY', '604': 'PER', '608': 'PHL', '616': 'POL',
  '620': 'PRT', '634': 'QAT', '642': 'ROU', '643': 'RUS', '646': 'RWA',
  '659': 'KNA', '662': 'LCA', '670': 'VCT', '882': 'WSM', '674': 'SMR',
  '678': 'STP', '682': 'SAU', '686': 'SEN', '688': 'SRB', '694': 'SLE',
  '703': 'SVK', '705': 'SVN', '90':  'SLB', '706': 'SOM', '710': 'ZAF',
  '728': 'SSD', '724': 'ESP', '144': 'LKA', '729': 'SDN', '740': 'SUR',
  '748': 'SWZ', '752': 'SWE', '756': 'CHE', '760': 'SYR', '158': 'TWN',
  '762': 'TJK', '834': 'TZA', '764': 'THA', '626': 'TLS', '768': 'TGO',
  '776': 'TON', '780': 'TTO', '788': 'TUN', '792': 'TUR', '795': 'TKM',
  '798': 'TUV', '800': 'UGA', '804': 'UKR', '784': 'ARE', '826': 'GBR',
  '840': 'USA', '858': 'URY', '860': 'UZB', '548': 'VUT', '862': 'VEN',
  '704': 'VNM', '887': 'YEM', '894': 'ZMB', '716': 'ZWE', '275': 'PSE',
  '336': 'VAT', '352': 'ISL', '690': 'SYC',
  // Shapes on the world map that were missing until a test checked every one
  // (Armenia and Puerto Rico are scored and had been drawn grey):
  '51':  'ARM', '630': 'PRI', '304': 'GRL', '732': 'ESH', '238': 'FLK',
  '260': 'ATF', '540': 'NCL', '10':  'ATA',
}

/**
 * Alpha-3 code for a world-map feature ID, or undefined if unknown.
 *
 * The map file writes IDs as zero-padded strings ("076" for Brazil), while the
 * table above is keyed without padding ("76"). Converting through a number makes
 * both spellings agree. Before this, every country with a code below 100 —
 * Afghanistan, Australia, Brazil, Argentina, Algeria and others — showed as "no data".
 */
export function iso3FromMapId(id: string | number | undefined): string | undefined {
  if (id === undefined) return undefined
  return numericToIso3[String(Number(id))]
}
