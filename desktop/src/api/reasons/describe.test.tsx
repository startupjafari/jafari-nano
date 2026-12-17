import { render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { VerdictDetails } from '../../components/License';
import { LOCALES, setLocale, type Dict } from '../../shared/lib/i18n';
import { describeReason, isKnownReason, pairedReasons } from './describe';
import {
  compatReasonMessages,
  downloadReasonMessages,
  fitReasonMessages,
  fusionReasonMessages,
  licenseReasonMessages,
} from './messages';

afterEach(() => setLocale('ru'));

describe('describeReason', () => {
  it('falls back to the English message for an unknown or missing code', () => {
    expect(describeReason({ code: 'nobody.knows', message: 'raw text' }, 'kk')).toBe('raw text');
    expect(describeReason({ message: 'old server' }, 'ru')).toBe('old server');
    expect(describeReason({ code: null, message: 'null code' }, 'en')).toBe('null code');
  });

  it('keeps error.* codes in English (the detail is the whole error text)', () => {
    const r = { code: 'error.io_error', message: 'I/O error: denied', params: { detail: 'x' } };
    expect(describeReason(r, 'kk')).toBe('I/O error: denied');
    expect(isKnownReason('error.io_error')).toBe(false);
  });

  it('renders a known code with params in each locale', () => {
    const r = {
      code: 'notice.name_prefix',
      message: 'The model name "x" must begin with "Llama".',
      params: { name: 'x', prefix: 'Llama' },
    };
    expect(describeReason(r, 'kk')).toBe('«x» модель атауы «Llama» деп басталуы керек.');
    expect(describeReason(r, 'ru')).toBe('Имя модели «x» должно начинаться с «Llama».');
    expect(describeReason(r, 'en')).toBe(r.message);
  });

  it('shows the English message rather than a raw placeholder when a param is missing', () => {
    const r = { code: 'license.agreement', message: 'Llama is an agreement…' };
    expect(describeReason(r, 'ru')).toBe('Llama is an agreement…');
  });

  it('uses the <code>.no_<param> variant for an absent optional param', () => {
    const r = { code: 'identify.unknown', message: 'missing…', params: { op: 'merge' } };
    expect(describeReason(r, 'ru')).toBe(
      'Лицензия отсутствует или неизвестна; её условия неизвестны; проверьте их перед операцией «слияние».',
    );
    const lineage = { code: 'lineage_unmeasured', message: 'weight similarity was not measured' };
    expect(describeReason(lineage, 'kk')).toBe('Салмақтардың ұқсастығы өлшенбеді');
  });

  it('translates closed-set values via @param.value and honours overrides', () => {
    const r = {
      code: 'offload.dense',
      message: 'performance warning…',
      params: { storage: 'hdd', disk_mbps: '120', rate_source: 'measured', tps: '0.5' },
    };
    const ru = describeReason(r, 'ru');
    expect(ru).toContain('с HDD 120 МБ/с (измерено)');
    expect(ru).toContain('≤ 0.5 токенов/с');
    expect(describeReason(r, 'ru', { tps: '0,5' })).toContain('≤ 0,5 токенов/с');
  });

  it('prefixes rel_path the template does not use (a job failed by a file)', () => {
    const r = {
      code: 'download.hash_mismatch',
      message: 'a.bin: SHA-256 mismatch…',
      params: { file: 'a.bin', expected: 'aa', actual: 'bb', rel_path: 'a.bin' },
    };
    expect(describeReason(r, 'ru')).toBe(
      'a.bin: SHA-256 a.bin не совпадает: ожидалось aa, получено bb',
    );
  });

  it('pairs texts with their structured list only when lengths match', () => {
    const details = [{ code: 'compat.no_tokenizer', message: 'model metadata has no tokenizer' }];
    expect(pairedReasons(['model metadata has no tokenizer'], details)).toEqual(details);
    expect(pairedReasons(['a', 'b'], details)).toEqual([{ message: 'a' }, { message: 'b' }]);
    expect(pairedReasons(['a'], undefined)).toEqual([{ message: 'a' }]);
  });

  it('has no key shared between the reason catalogs (one code → one template)', () => {
    const seen = new Map<string, string>();
    const catalogs = {
      license: licenseReasonMessages,
      fusion: fusionReasonMessages,
      compat: compatReasonMessages,
      fit: fitReasonMessages,
      download: downloadReasonMessages,
    };
    for (const [name, m] of Object.entries(catalogs)) {
      for (const key of Object.keys(m.ru as Dict)) {
        expect(seen.get(key), `${key} in ${name} and ${seen.get(key)}`).toBeUndefined();
        seen.set(key, name);
      }
      for (const l of LOCALES) expect(Object.keys(m[l]).length).toBe(Object.keys(m.ru).length);
    }
  });
});

describe('reasons on screens', () => {
  it('a license verdict shows the Kazakh text and keeps the code', () => {
    setLocale('kk');
    render(
      <VerdictDetails
        verdict={{
          verdict: 'requires_confirmation',
          conditions: [],
          reasons: [
            {
              code: 'license.agreement',
              message:
                'Llama 3.2 Community License is an agreement with use restrictions; using the model means accepting it.',
              params: { license: 'Llama 3.2 Community License' },
            },
          ],
        }}
      />,
    );
    expect(
      screen.getByText(
        'Llama 3.2 Community License — пайдалану шектеулері бар келісім; модельді пайдалану оны қабылдауды білдіреді.',
      ),
    ).toBeInTheDocument();
    expect(screen.getByText('license.agreement')).toBeInTheDocument();
  });

  it('an unknown code keeps the server English text', () => {
    setLocale('kk');
    render(
      <VerdictDetails
        verdict={{
          verdict: 'forbidden',
          reasons: [{ code: 'future.reason', message: 'Something new happened.' }],
        }}
      />,
    );
    expect(screen.getByText('Something new happened.')).toBeInTheDocument();
  });
});
